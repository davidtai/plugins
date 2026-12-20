#!/usr/bin/env bash
# Stage a sources-and-headers-only mlx-serve plugin kit for `zig build check -Dmlx-serve-kit=<dest>`
# (no libmlx/libmlxc build). Usage: scripts/fetch-kit-headers.sh [<dest>] (default: .kit/kit-headers).
# Env: MLX_SERVE_KIT (existing kit), MLX_SERVE_SRC_DIR (override .kit-src). Prints staged path on stdout.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VERSION="$(tr -d '[:space:]' < "$ROOT/KIT_VERSION")"
REF="$(tr -d '[:space:]' < "$ROOT/MLX_SERVE_REF")"
DEST="${1:-$ROOT/.kit/kit-headers}"

if [ -f "$DEST/.version" ] && [ "$(cat "$DEST/.version")" = "$VERSION" ] \
  && [ "$(cat "$DEST/.ref" 2>/dev/null)" = "$REF" ] \
  && [ "$(cat "$DEST/.mode" 2>/dev/null)" = "headers-only" ]; then
  echo "[fetch-kit-headers] headers-only kit $VERSION at mlx-serve $REF already staged at $DEST" >&2
  printf '%s\n' "$DEST"
  exit 0
fi

TMP="$(mktemp -d)"
trap 'rm -rf "$TMP"' EXIT
STAGE="$TMP/kit"
mkdir -p "$STAGE"

stage_from_source() {
  local src
  if [ -n "${MLX_SERVE_SRC_DIR:-}" ]; then
    src="$("$ROOT/scripts/fetch-source.sh" "$REF" "$MLX_SERVE_SRC_DIR")"
  else
    src="$("$ROOT/scripts/fetch-source.sh")"
  fi
  git -C "$src" submodule update -q --init --depth 1 lib/mlx-src lib/mlxc-src >&2

  # Reset submodules and apply mlx-serve's patch list cleanly so staged headers match a full kit build.
  git -C "$src/lib/mlx-src" checkout -q -- . >&2
  git -C "$src/lib/mlxc-src" checkout -q -- . >&2
  local patch_files=()
  if [ -f "$src/scripts/build-mlx-patches.txt" ]; then
    local dir patch
    while read -r dir patch || [ -n "$dir" ]; do
      case "$dir" in ''|\#*) continue ;; esac
      patch_files+=("$src/$patch")
      git -C "$src/$dir" apply "$src/$patch" >&2
    done < "$src/scripts/build-mlx-patches.txt"
  fi

  local mlx_sha mlxc_sha patch_sha deploy_target
  mlx_sha="$(git -C "$src/lib/mlx-src" rev-parse --short=12 HEAD)"
  mlxc_sha="$(git -C "$src/lib/mlxc-src" rev-parse --short=12 HEAD)"
  patch_sha="$(cat /dev/null ${patch_files[@]+"${patch_files[@]}"} | shasum | cut -c1-12)"
  deploy_target="${MLX_DEPLOYMENT_TARGET:-26.2}"
  printf 'mlx=%s mlxc=%s patch=%s target=%s\n' "$mlx_sha" "$mlxc_sha" "$patch_sha" "$deploy_target" > "$STAGE/mlx.version"

  # Stage src/ (excluding server-only engines/, host/, plugins/) and write the kit's foreign_builtin.zig stub.
  mkdir -p "$STAGE/src"
  local entry base
  for entry in "$src"/src/*; do
    base="$(basename "$entry")"
    case "$base" in
      engines|host|plugins) continue ;;
    esac
    cp -R "$entry" "$STAGE/src/$base"
  done
  if [ -f "$STAGE/src/sdk/quant/foreign_builtin.zig" ]; then
    cat > "$STAGE/src/sdk/quant/foreign_builtin.zig" <<'ZIG'
//! The kit's list of the server's foreign formats: none. A plugin registers its own with `foreign.register`.

const Format = @import("foreign.zig").Format;
pub const formats = [_]Format{};
ZIG
  fi

  # Stage lib/mlx_steel_sources.zig and the Metal kernel headers it embeds from lib/mlx-src.
  mkdir -p "$STAGE/lib"
  cp "$src/lib/mlx_steel_sources.zig" "$STAGE/lib/mlx_steel_sources.zig"
  local steel_kernels="$src/lib/mlx-src/mlx/backend/metal/kernels"
  [ -d "$steel_kernels" ] || { echo "[fetch-kit-headers] missing $steel_kernels" >&2; exit 1; }
  (
    cd "$src"
    find lib/mlx-src/mlx/backend/metal/kernels -name '*.h' -print0 | while IFS= read -r -d '' rel; do
      mkdir -p "$STAGE/$(dirname "$rel")"
      cp "$rel" "$STAGE/$rel"
    done
  )

  # Stage public mlx-c headers from lib/mlxc-src/mlx/c.
  mkdir -p "$STAGE/include/mlx/c"
  cp "$src"/lib/mlxc-src/mlx/c/*.h "$STAGE/include/mlx/c/"
  if [ -d "$src/lib/mlxc-src/mlx/c/private" ]; then
    mkdir -p "$STAGE/include/mlx/c/private"
    cp "$src"/lib/mlxc-src/mlx/c/private/*.h "$STAGE/include/mlx/c/private/"
  fi
}

if [ -n "${MLX_SERVE_KIT:-}" ]; then
  [ -f "$MLX_SERVE_KIT/src/kit.zig" ] && [ -f "$MLX_SERVE_KIT/include/mlx/c/mlx.h" ] \
    && [ -f "$MLX_SERVE_KIT/lib/mlx_steel_sources.zig" ] && [ -f "$MLX_SERVE_KIT/mlx.version" ] \
    || { echo "[fetch-kit-headers] MLX_SERVE_KIT=$MLX_SERVE_KIT is missing required kit sources/headers" >&2; exit 1; }
  echo "[fetch-kit-headers] staging from MLX_SERVE_KIT=$MLX_SERVE_KIT" >&2
  cp -R "$MLX_SERVE_KIT/src" "$STAGE/src"
  cp -R "$MLX_SERVE_KIT/lib" "$STAGE/lib"
  cp -R "$MLX_SERVE_KIT/include" "$STAGE/include"
  cp "$MLX_SERVE_KIT/mlx.version" "$STAGE/mlx.version"
else
  TAG="$(git ls-remote https://github.com/ddalcu/mlx-serve "refs/tags/v$VERSION" "refs/tags/v$VERSION^{}" \
    | sort -k2 | tail -1 | cut -f1)"
  URL="https://github.com/ddalcu/mlx-serve/releases/download/v$VERSION/mlx-serve-plugin-kit-$VERSION.tar.gz"
  if [ "$TAG" = "$REF" ] && curl -fsSL "$URL" -o "$TMP/kit.tar.gz"; then
    echo "[fetch-kit-headers] staging from release v$VERSION kit asset (tag matches MLX_SERVE_REF $REF)" >&2
    mkdir "$TMP/x"
    tar -xzf "$TMP/kit.tar.gz" -C "$TMP/x"
    extracted_dirs=("$TMP/x"/mlx-serve-plugin-kit-*)
    if [ "${#extracted_dirs[@]}" -ne 1 ] || [ ! -d "${extracted_dirs[0]}" ]; then
      echo "[fetch-kit-headers] unexpected layout in release kit archive" >&2
      exit 1
    fi
    EXTRACTED="${extracted_dirs[0]}"
    cp -R "$EXTRACTED/src" "$STAGE/src"
    cp -R "$EXTRACTED/lib" "$STAGE/lib"
    cp -R "$EXTRACTED/include" "$STAGE/include"
    cp "$EXTRACTED/mlx.version" "$STAGE/mlx.version"
  else
    echo "[fetch-kit-headers] staging sources and headers from mlx-serve $REF (no cmake/MLX build)" >&2
    stage_from_source
  fi
fi

# Verify every file required by qwen4_hint8's check step exists before committing DEST.
for req in src/kit.zig lib/mlx_steel_sources.zig include/mlx/c/mlx.h mlx.version; do
  [ -f "$STAGE/$req" ] || { echo "[fetch-kit-headers] staged kit missing $req" >&2; exit 1; }
done

printf '%s\n' "$VERSION" > "$STAGE/.version"
printf '%s\n' "$REF" > "$STAGE/.ref"
printf 'headers-only\n' > "$STAGE/.mode"

mkdir -p "$(dirname "$DEST")"
rm -rf "$DEST"
mv "$STAGE" "$DEST"
echo "[fetch-kit-headers] staged headers-only kit $VERSION (mlx-serve $REF) at $DEST" >&2
printf '%s\n' "$DEST"
