#!/bin/bash
# Rewrite model files into small ZFS records, byte for byte. Runs ON THE ZFS HOST;
# swapctl pipes it over ssh (`ssh host bash -s -- DATASET RECORDSIZE REL...`), so
# nothing has to be installed there.
#
# Why: recordsize only applies when a block is written, and the models dataset
# uses large records (1M) so whole-weight loads stay fast. Some runtimes read one
# tensor row by row at decode time with O_DIRECT (the per-layer token embedding
# table of the qwen4exp family). With 1M records every 4 KiB row read pulls a
# whole megabyte, which stalled decode. `cp` does not help: ZFS block cloning
# keeps the old blocks, so the file is rewritten with dd while the dataset's
# recordsize is temporarily small, then compared with cmp and renamed over.
#
# Output: one line per file, "RECORDS-OK <rel> <blocksize>", "RECORDS-SKIP <rel>
# <reason>" or "RECORDS-FAIL <rel> <reason>"; exit status 0 only if nothing failed.
set -u
DS=${1:?dataset}; RS=${2:?recordsize}; shift 2

MP=$(zfs get -H -o value mountpoint "$DS") || { echo "RECORDS-FAIL - no dataset $DS"; exit 2; }
[ -d "$MP" ] || { echo "RECORDS-FAIL - mountpoint $MP missing"; exit 2; }

exec 9>/run/zfs-rewrite-records.lock
flock -w 7200 9 || { echo "RECORDS-FAIL - lock timeout"; exit 2; }

read -r ORIG_RS ORIG_SRC < <(zfs get -H -o value,source recordsize "$DS")
restore() {
    if [ "$ORIG_SRC" = local ]; then zfs set recordsize="$ORIG_RS" "$DS"; else zfs inherit recordsize "$DS"; fi
}

blocksize() {  # data block size of a file as zdb reports it, e.g. 16K or 1M
    local ino
    ino=$(stat -c %i "$1") || return 1
    zdb -dddd "$DS" "$ino" 2>/dev/null | awk '/^ *Object +lvl/{h=1; next} h && $1 ~ /^[0-9]+$/ {print $4; exit}'
}

bytes() { numfmt --from=iec "${1%B}"; }  # 16K -> 16384, 1M -> 1048576

rc=0; changed=0
for rel in "$@"; do
    case "$rel" in /*|*..*|"") echo "RECORDS-FAIL $rel bad path"; rc=1; continue;; esac
    f="$MP/$rel"
    if [ ! -f "$f" ] || [ -L "$f" ]; then echo "RECORDS-FAIL $rel not a regular file"; rc=1; continue; fi
    cur=$(blocksize "$f")
    if [ -n "$cur" ] && [ "$(bytes "$cur")" -le "$(bytes "$RS")" ]; then echo "RECORDS-SKIP $rel already $cur"; continue; fi
    if fuser "$f" >/dev/null 2>&1; then echo "RECORDS-FAIL $rel in use"; rc=1; continue; fi
    need=$(stat -c %s "$f"); avail=$(df -B1 --output=avail "$MP" | tail -1)
    if [ "$avail" -lt $((need + need / 10)) ]; then echo "RECORDS-FAIL $rel needs $need bytes free, have $avail"; rc=1; continue; fi
    if [ $changed = 0 ]; then
        trap restore EXIT
        zfs set recordsize="$RS" "$DS" || { echo "RECORDS-FAIL - cannot set recordsize"; exit 2; }
        changed=1
    fi
    tmp="$f.records-tmp"
    if ! dd if="$f" of="$tmp" bs=16M conv=fsync status=none; then
        rm -f -- "$tmp"; echo "RECORDS-FAIL $rel dd"; rc=1; continue
    fi
    if ! cmp -s "$f" "$tmp"; then
        rm -f -- "$tmp"; echo "RECORDS-FAIL $rel cmp mismatch"; rc=1; continue
    fi
    chown --reference="$f" "$tmp"; chmod --reference="$f" "$tmp"; touch --reference="$f" "$tmp"
    mv -f -- "$tmp" "$f"
    zpool sync "${DS%%/*}"  # zdb reads the on-disk state
    echo "RECORDS-OK $rel $(blocksize "$f")"
done
exit $rc
