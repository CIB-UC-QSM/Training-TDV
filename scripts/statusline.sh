#!/usr/bin/env bash
# Statusline de Claude Code: estado de las dos GPUs y si hay una tanda en vuelo.
#
# Existe por la regla 3 —no se mide con las GPUs ocupadas—, que hoy se contesta gastando contexto
# en un `nvidia-smi`. La salida se cachea 5 s porque el statusline se refresca seguido y
# `nvidia-smi` tarda 50-200 ms.
#
#     echo '{}' | scripts/statusline.sh
set -u

CACHE="${TMPDIR:-/tmp}/statusline-tdv-$(id -u)"
if [[ -f "$CACHE" ]] && (( $(date +%s) - $(stat -c %Y "$CACHE" 2>/dev/null || echo 0) < 5 )); then
  cat "$CACHE"; exit 0
fi

gpu=""
if command -v nvidia-smi >/dev/null 2>&1; then
  while IFS=, read -r i usado util; do
    gpu+="$(printf 'GPU%s %s%%/%sMiB  ' "${i// /}" "${util// /}" "${usado// /}")"
  done < <(nvidia-smi --query-gpu=index,memory.used,utilization.gpu \
           --format=csv,noheader,nounits 2>/dev/null | awk -F', ' '{print $1","$2","$3}')
fi
[[ -z "$gpu" ]] && gpu="sin nvidia-smi  "

# Las corridas de este usuario: unidades systemd `tdv-*` activas (una por corrida o grid; los
# procesos de otro usuario no cuentan).
mapfile -t unidades < <(systemctl --user list-units 'tdv-*' --state=active --no-legend --plain \
                        2>/dev/null | awk '{sub(/\.service$/, "", $1); print $1}')
if (( ${#unidades[@]} > 0 )); then
  tanda="⏵ ${unidades[*]}"
else
  tanda="○ nada corriendo"
fi

printf '%s%s' "$gpu" "$tanda" | tee "$CACHE"
