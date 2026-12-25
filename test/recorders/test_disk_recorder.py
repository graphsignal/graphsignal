import os
import shutil
import tempfile
import unittest

import graphsignal.watcher
from graphsignal.recorders import disk_recorder
from graphsignal.recorders.disk_recorder import DiskRecorder
from graphsignal.signals.routes import build_payload
from test.test_utils import configure_test_watcher, find_metric

PID = 4242
CTR = 'ab' * 32
MIB = 1 << 20

OVERLAY_ROOT = '100 90 0:71 / / rw,relatime - overlay overlay rw,lowerdir=l/AAAA:l/BBBB,upperdir=cd/diff,workdir=cd/work'
PROC = '101 100 0:75 / /proc rw,nosuid - proc proc rw'


def docker_files(device, source, prefix=''):
    """The bind mounts Docker makes from <data-root>/containers/<id>/."""
    return [f'{110 + i} 100 {device} {prefix}/containers/{CTR}/{name} /etc/{name} '
            f'rw,relatime - xfs {source} rw,usrquota,prjquota'
            for i, name in enumerate(('hostname', 'hosts', 'resolv.conf'))]


class FakeHost:
    """/proc/<pid>/mountinfo, /proc/diskstats and the block devices in /sys."""

    def __init__(self, root):
        self.proc = os.path.join(root, 'proc')
        self.sys = os.path.join(root, 'sys')
        os.makedirs(os.path.join(self.proc, str(PID)))
        for path in ('dev/block', 'class/block'):
            os.makedirs(os.path.join(self.sys, path))
        self.stats = {}  # name -> 8 values

    def add_device(self, number, name, parent=None, iostats='1'):
        parts = ['devices', 'x', 'block'] + ([parent] if parent else []) + [name]
        path = os.path.join(self.sys, *parts)
        os.makedirs(os.path.join(path, 'queue') if not parent else path)
        if parent:
            self._write(os.path.join(path, 'partition'), '1\n')
        else:
            self._write(os.path.join(path, 'queue', 'iostats'), iostats + '\n')
        os.symlink(path, os.path.join(self.sys, 'dev', 'block', number))
        os.symlink(path, os.path.join(self.sys, 'class', 'block', name))
        self.stats.setdefault(name.replace('!', '/'), [0] * 8)

    def set_mounts(self, *lines):
        self._write(os.path.join(self.proc, str(PID), 'mountinfo'),
                    '\n'.join(lines) + '\n')

    def remove_mounts(self):
        os.unlink(os.path.join(self.proc, str(PID), 'mountinfo'))

    def io(self, name, op, operations=0, size=0, ms=0):
        base = 0 if op == 'read' else 4
        values = self.stats[name]
        values[base] += operations
        values[base + 2] += size // 512
        values[base + 3] = (values[base + 3] + ms) % (1 << 32)
        self.flush()

    def flush(self, tail=' 0 10 10 0 0 0 0 5 5'):
        self._write(os.path.join(self.proc, 'diskstats'), ''.join(
            f' 259 {i} {name} {" ".join(map(str, values))}{tail}\n'
            for i, (name, values) in enumerate(self.stats.items())))

    @staticmethod
    def _write(path, text):
        with open(path, 'w') as f:
            f.write(text)


class DiskRecorderTest(unittest.TestCase):
    def setUp(self):
        self.watcher = configure_test_watcher()
        self.root = tempfile.mkdtemp()
        self.host = FakeHost(self.root)
        self.now = 1000.0

    def tearDown(self):
        graphsignal.watcher.shutdown()
        shutil.rmtree(self.root, ignore_errors=True)

    def _recorder(self):
        self.host.flush()
        recorder = DiskRecorder(root_pid=PID, pid=PID, proc_root=self.host.proc,
                                sysfs_root=self.host.sys, clock=lambda: self.now)
        recorder.setup()
        return recorder

    def _tick(self, recorder, seconds=1.0):
        self.now += seconds
        recorder.on_tick()

    def _metric(self, name, device, op):
        return find_metric(self.watcher.metric_store().export(), name,
                           {'disk.device': device, 'op': op})

    def _bytes(self, device, op='read'):
        metric = self._metric('disk_bytes', device, op)
        return metric.datapoint['total'] if metric else None

    def _latency(self, device, op='read'):
        metric = self._metric('disk_operation_nanoseconds', device, op)
        return (metric.datapoint['count'], metric.datapoint['sum']) if metric else None

    def _devices(self):
        return {m.tags['disk.device'] for m in self.watcher.metric_store().export()
                if m.name == 'disk_bytes'}

    # ------------------------------------------------------------ values

    def test_bytes_and_latency_since_first_read(self):
        self.host.add_device('259:0', 'nvme0n1')
        self.host.set_mounts('32 1 259:0 / / rw - ext4 /dev/nvme0n1 rw')
        self.host.io('nvme0n1', 'read', operations=1000, size=500 * MIB, ms=900)
        recorder = self._recorder()
        self._tick(recorder)
        # What the host did before is not the run's.
        self.assertEqual(self._bytes('nvme0n1'), 0)
        self.assertIsNone(self._latency('nvme0n1'))

        self.host.io('nvme0n1', 'read', operations=64, size=64 * MIB, ms=16)
        self.host.io('nvme0n1', 'write', operations=10, size=5 * MIB, ms=30)
        self._tick(recorder)
        self.assertEqual(self._bytes('nvme0n1'), 64 * MIB)
        self.assertEqual(self._latency('nvme0n1'), (64, 16_000_000))
        self.assertEqual(self._bytes('nvme0n1', 'write'), 5 * MIB)
        self.assertEqual(self._latency('nvme0n1', 'write'), (10, 30_000_000))

        # /signals shows the mean without bins.
        entry = next(m for m in build_payload()['metrics']
                     if m['name'] == 'disk_operation_nanoseconds'
                     and m['tags'] == {'disk.device': 'nvme0n1', 'op': 'read'})
        self.assertEqual(entry['stats']['mean'], 250_000)
        self.assertIsNone(entry['stats']['p95'])

    def test_old_kernel_without_discard_and_flush_fields(self):
        self.host.add_device('8:0', 'sda')
        self.host.set_mounts('32 1 8:0 / / rw - ext4 /dev/sda rw')
        recorder = self._recorder()
        self.host.io('sda', 'read', operations=1, size=MIB, ms=1)
        self.host.flush(tail=' 0 10 10')
        self._tick(recorder)
        self.assertEqual(self._bytes('sda'), MIB)

    def test_time_counter_wraps(self):
        self.host.add_device('8:0', 'sda')
        self.host.set_mounts('32 1 8:0 / / rw - ext4 /dev/sda rw')
        self.host.io('sda', 'read', operations=5, size=MIB, ms=(1 << 32) - 10)
        recorder = self._recorder()
        self.host.io('sda', 'read', operations=2, size=MIB, ms=30)
        self._tick(recorder)
        self.assertEqual(self._latency('sda'), (2, 30_000_000))

    def test_replaced_device_never_goes_backwards(self):
        self.host.add_device('8:0', 'sda')
        self.host.set_mounts('32 1 8:0 / / rw - ext4 /dev/sda rw')
        self.host.io('sda', 'read', operations=100, size=100 * MIB, ms=100)
        recorder = self._recorder()
        self.host.io('sda', 'read', operations=10, size=10 * MIB, ms=10)
        self._tick(recorder)
        self.host.stats['sda'] = [0] * 8
        self.host.io('sda', 'read', operations=3, size=3 * MIB, ms=6)
        self._tick(recorder)
        self.assertEqual(self._bytes('sda'), 13 * MIB)
        self.assertEqual(self._latency('sda'), (13, 16_000_000))

    def test_no_latency_where_the_driver_keeps_no_time(self):
        self.host.add_device('9:0', 'md0')
        self.host.set_mounts('32 1 9:0 / / rw - ext4 /dev/md0 rw')
        recorder = self._recorder()
        self.host.io('md0', 'read', operations=50, size=50 * MIB, ms=0)
        self._tick(recorder)
        self.assertEqual(self._bytes('md0'), 50 * MIB)
        self.assertIsNone(self._latency('md0'))

    def test_no_series_when_accounting_is_off(self):
        self.host.add_device('8:0', 'sda', iostats='0')
        self.host.set_mounts('32 1 8:0 / / rw - ext4 /dev/sda rw')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), set())

    # ------------------------------------------------------------ which disk

    def test_partition_reports_its_disk(self):
        self.host.add_device('253:0', 'vda')
        self.host.add_device('253:3', 'vda3', parent='vda')
        self.host.set_mounts('32 1 253:3 / / rw - ext4 /dev/vda3 rw')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), {'vda'})

    def test_docker_root_on_multipath_nvme(self):
        # RunPod: xfs on a whole NVMe with a user-namespace directory. The
        # path device nvme0c0n1 repeats the head's counts.
        self.host.add_device('259:1', 'nvme0n1')
        self.host.add_device('252:0', 'dm-0')
        self.host.stats['nvme0c0n1'] = [0] * 8
        self.host.set_mounts(
            OVERLAY_ROOT, PROC,
            *docker_files('259:1', '/dev/nvme0n1', prefix='/165536.165536'),
            # The NVIDIA runtime's binds come from the host's system disk.
            '120 100 252:0 /usr/lib/x86_64-linux-gnu/libcuda.so.1 /usr/lib/x86_64-linux-gnu/libcuda.so.1 ro - ext4 /dev/mapper/vg0-lv--0 rw',
            '121 100 252:0 /usr/lib/firmware/nvidia/1 /usr/lib/firmware/nvidia/1 ro - ext4 /dev/mapper/vg0-lv--0 rw')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), {'nvme0n1'})

    def test_docker_root_on_raid_reports_the_array_only(self):
        self.host.add_device('9:127', 'md127')
        self.host.add_device('259:0', 'nvme0n1')
        self.host.add_device('259:1', 'nvme1n1')
        self.host.set_mounts(OVERLAY_ROOT, *docker_files('9:127', '/dev/md127'))
        self._tick(self._recorder())
        self.assertEqual(self._devices(), {'md127'})

    def test_kubernetes_containerd_root_and_volume(self):
        # hostname and resolv.conf come from containerd's directory, hosts
        # from the kubelet's, here on another disk.
        sandbox = f'/io.containerd.grpc.v1.cri/sandboxes/{CTR}'
        self.host.add_device('259:0', 'nvme0n1')
        self.host.add_device('259:1', 'nvme1n1')
        self.host.add_device('259:2', 'nvme2n1')
        self.host.set_mounts(
            OVERLAY_ROOT, PROC,
            '110 100 259:0 /var/lib/kubelet/pods/u/etc-hosts /etc/hosts rw - ext4 /dev/nvme0n1 rw',
            f'111 100 259:1 {sandbox}/hostname /etc/hostname rw - ext4 /dev/nvme1n1 rw',
            f'112 100 259:1 {sandbox}/resolv.conf /etc/resolv.conf rw - ext4 /dev/nvme1n1 rw',
            '113 100 259:2 / /models ro - ext4 /dev/nvme2n1 rw')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), {'nvme1n1', 'nvme2n1'})

    def test_podman_root_is_not_guessed(self):
        # Its container files are on a tmpfs under /run.
        self.host.set_mounts(
            OVERLAY_ROOT,
            '111 100 0:25 /containers/x/hostname /etc/hostname rw - tmpfs tmpfs rw',
            '112 100 0:25 /containers/x/resolv.conf /etc/resolv.conf rw - tmpfs tmpfs rw')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), set())

    def test_btrfs_by_source(self):
        self.host.add_device('259:0', 'nvme0n1')
        self.host.add_device('259:2', 'nvme0n1p2', parent='nvme0n1')
        self.host.set_mounts('32 1 0:30 /@ / rw - btrfs /dev/nvme0n1p2 rw')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), {'nvme0n1'})

    def test_name_with_a_slash(self):
        self.host.add_device('104:0', 'cciss!c0d0')
        self.host.set_mounts('32 1 104:0 / / rw - ext4 /dev/cciss/c0d0 rw')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), {'cciss/c0d0'})

    def test_filesystems_without_a_disk(self):
        self.host.add_device('7:1', 'loop1')
        self.host.set_mounts(
            '33 1 0:70 /volumes/v /data rw - fuse mfs#storage.example:9421 rw',
            '34 1 0:71 / /nfs rw - nfs4 10.0.0.1:/models rw',
            '35 1 0:72 / /dev/shm rw - tmpfs shm rw',
            '36 1 0:73 / /tank rw - zfs tank rw',
            '37 1 7:1 / /snap/core/1 ro - squashfs /dev/loop1 ro',
            'not a mount line')
        self._tick(self._recorder())
        self.assertEqual(self._devices(), set())

    def test_disk_mounted_later_and_target_gone(self):
        self.host.add_device('8:0', 'sda')
        self.host.add_device('8:16', 'sdb')
        root = '32 1 8:0 / / rw - ext4 /dev/sda rw'
        self.host.set_mounts(root)
        self.host.io('sdb', 'read', operations=9, size=9 * MIB, ms=9)
        recorder = self._recorder()
        self.host.set_mounts(root, '33 32 8:16 / /cache rw - ext4 /dev/sdb rw')
        self._tick(recorder)
        self.assertEqual(self._devices(), {'sda'})
        self._tick(recorder, disk_recorder.DISCOVERY_INTERVAL_SEC)
        self.assertEqual(self._bytes('sdb'), 0)

        self.host.remove_mounts()
        self.host.io('sdb', 'read', operations=1, size=MIB, ms=1)
        self._tick(recorder, disk_recorder.DISCOVERY_INTERVAL_SEC)
        self.assertEqual(self._bytes('sdb'), MIB)

    def test_disk_cap(self):
        mounts = []
        for i in range(disk_recorder.MAX_DISKS + 3):
            self.host.add_device(f'8:{i}', f'sd{i}')
            mounts.append(f'{40 + i} 1 8:{i} / /disk{i} rw - ext4 /dev/sd{i} rw')
        self.host.set_mounts(*mounts)
        self._tick(self._recorder())
        self.assertEqual(len(self._devices()), disk_recorder.MAX_DISKS)

    def test_no_proc(self):
        recorder = DiskRecorder(root_pid=PID, pid=PID, proc_root='/nonexistent',
                                sysfs_root='/nonexistent', clock=lambda: self.now)
        recorder.setup()
        self._tick(recorder)
        self.assertEqual(self._devices(), set())
