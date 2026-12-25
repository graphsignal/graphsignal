import logging
import os
import time

import graphsignal
import graphsignal.watcher
from graphsignal.recorders.base_recorder import BaseRecorder

logger = logging.getLogger('graphsignal')

# Local disks under the workload's filesystems, from /proc/diskstats: bytes
# and mean request time. The counters are the host's, so other containers on
# the same disk are in them; process_disk_bytes (ProcessRecorder) is the
# workload's own part. The recorder runs for the root target only.
#
# /proc/diskstats lists every disk of the host, in a container too. Only the
# device a filesystem is mounted from is reported: the array or logical volume
# itself, not the drives under it, so adding up devices counts nothing twice.
#
# A filesystem without a block device (FUSE, NFS, tmpfs, ZFS) has no series.
#
# Counters are totals since the recorder's first read.

DISCOVERY_INTERVAL_SEC = 60.0
# A tick landing slightly before the due time still runs it.
DUE_SLACK_SEC = 0.1
MAX_DISKS = 16

# /proc/diskstats counts 512-byte sectors whatever the disk's sector size.
SECTOR_BYTES = 512
# Request time is printed as a 32-bit number of milliseconds and wraps.
TIME_WRAP_MS = 1 << 32

_IGNORED_DEVICES = ('loop', 'ram', 'zram')

# Mounts here are the system's or the container runtime's (the NVIDIA runtime
# binds firmware and libraries from the host's system disk), not the
# workload's data.
_SYSTEM_DIRS = ('/boot', '/dev', '/etc', '/lib', '/proc', '/sys', '/usr/bin',
                '/usr/lib', '/usr/sbin')

# A container's root is an overlay and names no device, but the runtime
# bind-mounts these from its own directory on the host, normally on the disk
# that holds the container's layers: Docker from <data-root>/containers/<id>/,
# containerd's Kubernetes plugin from its sandboxes/<id>/. /etc/hosts is not
# one of them: in Kubernetes it comes from the kubelet's directory.
_CONTAINER_FILES = ('/etc/hostname', '/etc/resolv.conf')

# op -> index of (operations, sectors, milliseconds) among the value fields
_OP_FIELDS = {'read': (0, 2, 3), 'write': (4, 6, 7)}


class _Totals:
    __slots__ = ('last', 'operations', 'sectors', 'milliseconds')

    def __init__(self):
        self.last = None
        self.operations = 0
        self.sectors = 0
        self.milliseconds = 0

    def update(self, raw):
        if self.last is not None:
            operations, sectors, milliseconds = (
                now - before for now, before in zip(raw, self.last))
            if operations < 0 or sectors < 0:
                # The device was replaced by a new one of the same name:
                # everything it has counted is new.
                operations, sectors, milliseconds = raw
            elif milliseconds < 0:
                milliseconds += TIME_WRAP_MS
            self.operations += operations
            self.sectors += sectors
            self.milliseconds += milliseconds
        self.last = raw


class DiskRecorder(BaseRecorder):
    def __init__(self, root_pid=None, pid=None, args=None,
                 proc_root='/proc', sysfs_root='/sys', clock=time.monotonic):
        super().__init__(root_pid=root_pid, pid=pid, args=args)
        self._proc_root = proc_root
        self._sysfs_root = sysfs_root
        self._clock = clock
        self._disks = {}  # device name -> {op: _Totals}
        self._next_discovery = None
        self._cap_logged = False

    def setup(self):
        self._discover()
        self._next_discovery = self._clock() + DISCOVERY_INTERVAL_SEC
        # The first read is the baseline of every total.
        self._read()
        logger.debug('Disk recorder: %s', ', '.join(sorted(self._disks))
                     or 'no filesystem of the workload is on a local disk')

    def on_tick(self):
        if self._next_discovery is None:
            return
        now = self._clock()
        if now + DUE_SLACK_SEC >= self._next_discovery:
            self._discover()
            self._next_discovery = now + DISCOVERY_INTERVAL_SEC
        if self._disks:
            self._read()
            self._emit()

    # ------------------------------------------------------------ discovery

    def _discover(self):
        """Add the disks under the target's mounts. A disk stays once found,
        so its totals never restart."""
        for name in self._mounted_disks():
            if name in self._disks:
                continue
            if len(self._disks) >= MAX_DISKS:
                if not self._cap_logged:
                    self._cap_logged = True
                    logger.debug('Disk recorder: more than %d disks, the rest '
                                 'are not reported', MAX_DISKS)
                return
            self._disks[name] = {op: _Totals() for op in _OP_FIELDS}

    def _mounted_disks(self):
        path = os.path.join(self._proc_root, str(self.pid), 'mountinfo')
        try:
            # Paths are bytes to the kernel and need not be UTF-8.
            with open(path, errors='replace') as f:
                lines = f.read().splitlines()
        except OSError:
            return []

        names = []
        overlay_root = False
        container_files = {}
        for line in lines:
            # 36 35 98:0 /root /mount/point rw,noatime master:1 - ext4 /dev/sda1 rw
            left, separator, right = line.partition(' - ')
            fields, source_fields = left.split(), right.split()
            if not separator or len(fields) < 5 or len(source_fields) < 2:
                continue
            device, mount_point = fields[2], fields[4]
            fstype, source = source_fields[0], source_fields[1]
            if mount_point == '/':
                # The last mount on a mount point is the visible one.
                overlay_root = fstype == 'overlay'
            if mount_point in _CONTAINER_FILES:
                container_files[mount_point] = (device, source)
            elif not _in_system_dir(mount_point):
                names.append(self._disk_name(device, source))

        if overlay_root:
            for mount_point in _CONTAINER_FILES:
                name = self._disk_name(*container_files.get(mount_point, ('', '')))
                if name:
                    names.append(name)
                    break
        return [name for name in dict.fromkeys(names) if name]

    def _disk_name(self, device, source):
        """The /proc/diskstats name of the disk behind a mount, or None."""
        link = os.path.join(self._sysfs_root, 'dev', 'block', device)
        if not device or not os.path.exists(link):
            # btrfs mounts have a device number of their own; the source
            # names the disk.
            if not source.startswith('/dev/'):
                return None
            link = os.path.join(self._sysfs_root, 'class', 'block',
                                os.path.basename(source))
            if not os.path.exists(link):
                return None
        device_dir = os.path.realpath(link)
        if os.path.exists(os.path.join(device_dir, 'partition')):
            device_dir = os.path.dirname(device_dir)
        name = os.path.basename(device_dir)
        if name.startswith(_IGNORED_DEVICES):
            return None
        try:
            with open(os.path.join(device_dir, 'queue', 'iostats')) as f:
                if f.read().strip() == '0':
                    # Accounting is off: the counters stand still, which must
                    # not read as an idle disk.
                    return None
        except OSError:
            pass
        # sysfs writes the slash of a name such as cciss/c0d0 as '!'.
        return name.replace('!', '/')

    # ------------------------------------------------------------ reads

    def _read(self):
        try:
            with open(os.path.join(self._proc_root, 'diskstats')) as f:
                lines = f.read().splitlines()
        except OSError:
            return
        for line in lines:
            fields = line.split()
            if len(fields) < 11 or fields[2] not in self._disks:
                continue
            try:
                values = [int(value) for value in fields[3:11]]
            except ValueError:
                continue
            for op, totals in self._disks[fields[2]].items():
                totals.update(tuple(values[i] for i in _OP_FIELDS[op]))

    def _emit(self):
        watcher = graphsignal.watcher.watcher()
        now_ns = time.time_ns()
        for name, ops in self._disks.items():
            for op, totals in ops.items():
                if totals.last is None:
                    continue
                tags = {'disk.device': name, 'op': op}
                watcher.set_counter(
                    name='disk_bytes', total=totals.sectors * SECTOR_BYTES,
                    measurement_ts=now_ns, tags=tags)
                # No time at all since boot is a device whose driver does not
                # account it (md on older kernels), not an instant disk.
                if totals.operations > 0 and totals.last[2] > 0:
                    watcher.set_histogram(
                        name='disk_operation_nanoseconds',
                        count=totals.operations,
                        sum_val=totals.milliseconds * 1_000_000,
                        measurement_ts=now_ns, tags=tags)


def _in_system_dir(mount_point):
    return any(mount_point == d or mount_point.startswith(d + '/')
               for d in _SYSTEM_DIRS)
