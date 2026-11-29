"""Prespecified, read-only workloads on synthetic data or public OS metadata.
Each tuple names a distro executable and the arguments for its single fixed task.
"""
import shlex

GROUPS = {
    "text and records": """
cat data.txt
tac data.txt
head -n 8 data.txt
tail -n 8 data.txt
wc -lw data.txt
nl -ba data.txt
sort data.txt
uniq data.txt
cut -d, -f2 data.txt
paste data.txt second.txt
comm sorted.txt sorted.txt
join sorted.txt sorted.txt
tr a-z A-Z
fold -w 22 data.txt
fmt -w 40 data.txt
expand tabs.txt
unexpand -a tabs.txt
pr -t data.txt
numfmt --to=iec 4096
grep -F alpha data.txt
sed -n 1,8p data.txt
awk -F, '{print $1}' data.txt
diff data.txt data.txt
cmp data.txt data.txt
diff3 data.txt data.txt data.txt
sdiff data.txt data.txt
iconv -f UTF-8 -t UTF-16LE data.txt
od -An -tx1 data.txt
xxd data.txt
hexdump -C data.txt
strings data.txt
""",
    "encodings and compression": """
base32 data.txt
base64 data.txt
basenc --base64 data.txt
cksum data.txt
b2sum data.txt
md5sum data.txt
sha1sum data.txt
sha224sum data.txt
sha256sum data.txt
sha384sum data.txt
sha512sum data.txt
sum data.txt
gzip -c data.txt
bzip2 -c data.txt
xz -c data.txt
zstd -q -c data.txt
lz4 -q -c data.txt
tar -tf fixture.tar
unzip -Z1 fixture.zip
zipinfo -1 fixture.zip
openssl dgst -sha256 data.txt
""",
    "files and paths": """
ls -ln .
dir -n .
vdir -n .
stat data.txt
du -k data.txt
df -k .
basename a/b/c
dirname a/b/c
realpath data.txt
readlink -f data.txt
pathchk data.txt
test -s data.txt
find . -maxdepth 1 -type f
file data.txt
namei -n data.txt
findmnt -T .
mountpoint -q /proc
getconf PAGESIZE
lsattr data.txt
getfacl -cp data.txt
getfattr -d data.txt
""",
    "formats and programming": """
readelf -h /usr/bin/true
objdump -f /usr/bin/true
nm -D /usr/bin/true
size /usr/bin/true
c++filt _Z3foov
as --64 -o /dev/null fixture.s
ld --verbose
make -s -f Makefile
m4 macro.m4
jq -c . fixture.json
python3 -I -S -c 'print(sum(range(1000)))'
perl -e 'print 2**8'
ruby -e 'puts 2**8'
lua -e 'print(2^8)'
gawk -F, '{print $2}' data.txt
bash --noprofile --norc -c 'printf "%s" hello'
dash -c 'printf "%s" hello'
bc -q
dc -e '2 3 + p'
groff -Tascii fixture.roff
sqlite3 :memory: 'select 2+3;'
git -c user.name=Bench hash-object data.txt
""",
    "system queries and arithmetic": """
uname -sm
arch
nproc
id -u
groups
whoami
hostname
date -u -d @0 +%Y-%m-%d
cal 1 2025
locale charmap
localedef --list-archive
printf %s benign
expr 20 + 22
factor 12345
seq 1 50
shuf -n 2 data.txt
tsort graph.txt
free -b
uptime
getopt -o ab -- -a
lscpu
lsmem --summary
lsblk -dn -o TYPE
sysctl -n kernel.ostype
dpkg --print-architecture
dpkg-query -W libc6
apt-cache policy libc6
""",
}


def cases():
    return [(group, *shlex.split(line)) for group,lines in GROUPS.items()
            for line in lines.splitlines() if line.strip()]
