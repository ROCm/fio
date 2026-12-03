#!/usr/bin/env bash
#
# Build fio in a qemu-tool guest with an emulated AMD GPU and run the tests
# that need one. Invoked from the base fio directory of the branch under
# test, by .github/workflows/amd-vm-tests.yml.
#
# Usage: vm-tests.sh results.json
#
# The branch decides what runs: a test whose script or job file is not on
# it, or that needs a newer kernel than the guest has, is recorded as
# skipped with the reason. The exit status is non-zero if the build or any
# test failed.
set -u

RESULTS=${1:?usage: vm-tests.sh results.json}
# Scratch namespaces: two for the tests that take block devices, one for a
# filesystem. The guest's own disk is not an NVMe device.
DMABUF_DEVS=${AMD_CI_DMABUF_DEVS:-/dev/nvme0n1 /dev/nvme1n1}
FS_DEV=${AMD_CI_FS_DEV:-/dev/nvme2n1}
FS_DIR=/mnt/amd-ci
# Longest a test may take. A fio that hangs in the GPU runtime does not act
# on SIGTERM, so it is killed.
LIMIT="timeout --signal=KILL 900"

NO_DMABUF="io_uring of the guest's kernel, $(uname -r), does not register a dmabuf"

rows=$(mktemp)
failed=0

record() {
    printf '%s\t%s\t%s\t%s\n' "$1" "$2" "$3" "$4" >> "${rows}"
}

# run NAME COMMAND...
run() {
    local name=$1 start rc
    shift

    echo "::group::${name}"
    start=$(date +%s)
    "$@"
    rc=$?
    echo "::endgroup::"
    if [ "${rc}" -eq 0 ]; then
        record "${name}" passed $(($(date +%s) - start)) ""
    else
        echo "::error::${name} failed"
        if [ "${rc}" -eq 137 ]; then
            record "${name}" failed $(($(date +%s) - start)) "killed, it hung or took too long"
        else
            record "${name}" failed $(($(date +%s) - start)) "exit status ${rc}"
        fi
        failed=1
    fi
    return "${rc}"
}

skip() {
    echo "${1}: skipped, ${2}"
    record "$1" skipped 0 "$2"
}

# Whether io_uring takes a dmabuf as a registered buffer. fio asks for
# IORING_FEAT_REGBUF_TYPES among the features that io_uring_setup() reports,
# and so does this. The version of the kernel does not say: the feature is
# in Linux 7.4, and a distribution kernel may have it earlier or not at all.
kernel_has_dmabuf() {
    python3 - << 'PROBE'
import ctypes
import sys

IO_URING_SETUP = 425
IORING_FEAT_REGBUF_TYPES = 1 << 18

# struct io_uring_params is 120 bytes; features is its sixth 32 bit field.
params = (ctypes.c_uint32 * 30)()
fd = ctypes.CDLL(None, use_errno=True).syscall(IO_URING_SETUP, 4,
                                               ctypes.byref(params))
sys.exit(0 if fd >= 0 and params[5] & IORING_FEAT_REGBUF_TYPES else 1)
PROBE
}

has_option() {
    grep -q -- "$1" configure
}

build() {
    local flags=()

    if has_option --enable-libhipfile; then
        flags+=(--enable-libhipfile)
    fi
    if has_option --enable-rocm-dmabuf; then
        flags+=(--enable-rocm-dmabuf)
    fi
    # -Werror for the compile only. With it some of configure's probes fail
    # on warnings of their own and the feature is left out.
    ./configure "${flags[@]}" && make -j"$(nproc)" EXTFLAGS=-Werror
}

make_fs() {
    sudo mkfs.ext4 -q -F "${FS_DEV}" &&
        sudo mkdir -p "${FS_DIR}" &&
        sudo mount "${FS_DEV}" "${FS_DIR}" &&
        sudo chown "$(id -u)" "${FS_DIR}"
}

# The libhipfile examples have 16 threads per job, 96 in all, sharing one GPU.
# With an emulated GPU that many hang in the HIP runtime now and then: 3 of
# 5 runs of the hipFile example did, 2 of 20 with 2 threads per job and none
# of 20 with 1. So the examples are run with 1, and the POSIX one with 4M
# instead of 1G per thread, which would take far too long.
#
# libhipfile_example JOBFILE
libhipfile_example() {
    sed -e 's/^numjobs=16/numjobs=1/' -e 's/^size=1G/size=4m/' \
        "examples/$1" > "${FS_DIR}/$1" &&
        ${LIMIT} ./fio "${FS_DIR}/$1"
}

# dmabuf_test NAME EXPORTER
dmabuf_test() {
    local name=$1 exporter=$2

    if [ ! -f t/io_uring_dmabuf.py ]; then
        skip "${name}" "the branch has no t/io_uring_dmabuf.py"
    elif [ "${exporter}" = rocm ] && ! has_option --enable-rocm-dmabuf; then
        skip "${name}" "the branch has no dmabuf=rocm"
    elif ! kernel_has_dmabuf; then
        skip "${name}" "${NO_DMABUF}"
    else
        # shellcheck disable=SC2086
        run "${name}" sudo ${LIMIT} python3 t/io_uring_dmabuf.py --fio ./fio \
            --dut ${DMABUF_DEVS} --dmabuf "${exporter}"
    fi
}

# dmabuf_example NAME JOBFILE
dmabuf_example() {
    local name=$1 job=$2

    if [ ! -f "${job}" ]; then
        skip "${name}" "the branch has no ${job}"
    elif ! kernel_has_dmabuf; then
        skip "${name}" "${NO_DMABUF}"
    else
        # shellcheck disable=SC2086
        run "${name}" sudo ${LIMIT} ./fio "${job}"
    fi
}

write_results() {
    python3 - "${rows}" "${RESULTS}" "$(uname -r)" << 'EOF'
import json
import sys

tests = []
with open(sys.argv[1]) as rows:
    for row in rows:
        name, status, seconds, reason = row.rstrip("\n").split("\t")
        tests.append({"name": name, "status": status,
                      "seconds": int(seconds), "reason": reason or None})
with open(sys.argv[2], "w") as out:
    json.dump({"schema": 1, "kernel": sys.argv[3], "tests": tests}, out,
              indent=1)
    out.write("\n")
EOF
}

main() {
    local name

    echo "Linux $(uname -r), amdgpu $(amdgpu-probe --status 2> /dev/null)"

    if ! run "build" build; then
        write_results
        return 1
    fi

    # IO that hipFile cannot do directly between the storage and the GPU has
    # to fail, not be done with its fallback instead.
    export HIPFILE_ALLOW_COMPAT_MODE=false
    unset HIPFILE_FORCE_COMPAT_MODE
    export FIO_DIR=${FS_DIR} GPU_DEV_IDS=0

    if ! ./fio --enghelp | grep -q libhipfile; then
        for name in "libhipfile tests" "libhipfile example, hipFile IO" \
            "libhipfile example, POSIX IO"; do
            skip "${name}" "fio was built without libhipfile"
        done
    elif ! run "filesystem for libhipfile" make_fs; then
        :
    else
        if [ -f t/libhipfile.py ]; then
            # shellcheck disable=SC2086
            run "libhipfile tests" ${LIMIT} python3 t/libhipfile.py --fio ./fio \
                --directory "${FS_DIR}" --artifact-root "${FS_DIR}/artifacts"
        else
            skip "libhipfile tests" "the branch has no t/libhipfile.py"
        fi
        run "libhipfile example, hipFile IO" libhipfile_example libhipfile-hipfile.fio
        run "libhipfile example, POSIX IO" libhipfile_example libhipfile-posix.fio
    fi

    dmabuf_test "io_uring dmabuf tests, GPU memory" rocm
    dmabuf_test "io_uring dmabuf tests, udmabuf" udmabuf
    dmabuf_example "io_uring dmabuf example, GPU memory" examples/dmabuf-rocm.fio
    dmabuf_example "io_uring dmabuf example, udmabuf" examples/dmabuf.fio

    write_results
    return "${failed}"
}

main
