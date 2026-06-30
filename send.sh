#!/usr/bin/env bash
#
# 一键发送文件：把文件复制到 outbox/ 并提交、推送到远程仓库。
# 适用于 Linux / macOS / Git-Bash (Windows)。
#
# 用法:
#   ./send.sh <文件路径> [更多文件...]
# 示例:
#   ./send.sh report.xlsx
#   ./send.sh a.txt b.zip "/有空格 的路径/c.pdf"

set -euo pipefail

# 切换到脚本所在目录（即仓库根目录）
REPO_ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$REPO_ROOT"

fail() {
    echo ""
    echo "[失败] $1" >&2
    exit 1
}

# 1. 校验参数
if [ "$#" -eq 0 ]; then
    echo "用法: ./send.sh <文件路径> [更多文件...]"
    exit 1
fi

# 2. 确保 outbox 目录存在
OUTBOX="$REPO_ROOT/outbox"
mkdir -p "$OUTBOX"

# 3. 发送前先同步远程，避免推送被拒
echo "==> 同步远程仓库 (git pull --rebase) ..."
git pull --rebase --autostash || fail "git pull 失败，请先解决冲突后重试。"

# 4. 复制文件到 outbox
copied=()
for f in "$@"; do
    if [ ! -e "$f" ]; then
        echo "[跳过] 找不到: $f"
        continue
    fi
    name="$(basename "$f")"
    cp -R -f "$f" "$OUTBOX/$name"
    copied+=("$name")
    echo "  + $name"
done

if [ "${#copied[@]}" -eq 0 ]; then
    fail "没有任何有效文件被复制，已取消发送。"
fi

# 5. 提交
git add -- outbox
if [ -z "$(git status --porcelain -- outbox)" ]; then
    echo "[提示] 文件内容与远程一致，无需提交。"
    exit 0
fi

stamp="$(date '+%Y-%m-%d %H:%M:%S')"
joined="$(IFS=', '; echo "${copied[*]}")"
git commit -m "send: ${joined} @ ${stamp}" || fail "git commit 失败。"

# 6. 推送
echo "==> 推送到远程 ..."
git push || fail "git push 失败，请检查网络或权限。"

echo ""
echo "[成功] 已发送 ${#copied[@]} 个文件：${joined}"
echo "接收方执行 'git pull' 即可获取。"
