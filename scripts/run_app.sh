#!/bin/sh
set -eu
cd "$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)"
app_address=127.0.0.1
app_port=${COLLEGEDIMAG_PORT:-8501}
case "${1:-}" in
    --mobile)
        wifi_device="$(networksetup -listallhardwareports 2>/dev/null |
            awk '/^Hardware Port: (Wi-Fi|AirPort)$/ { getline; print $2; exit }')"
        wifi_ip="${COLLEGEDIMAG_WIFI_IP:-$(ifconfig "${wifi_device:-en0}" 2>/dev/null |
            awk '$1 == "inet" { print $2; exit }')}"
        if [ -z "$wifi_ip" ]; then
            printf '%s\n' 'No Wi-Fi IPv4 address found. Connect your Mac to Wi-Fi and retry.' >&2
            exit 1
        fi
        app_address="$wifi_ip"
        printf 'Phone URL: http://%s:%s\n' "$app_address" "$app_port"
        ;;
    '') ;;
    *)
        printf '%s\n' 'Usage: sh scripts/run_app.sh [--mobile]' >&2
        exit 2
        ;;
esac
exec .venv/bin/python -m streamlit run app.py --server.address "$app_address" --browser.serverAddress "$app_address" --server.port "$app_port" --server.headless true --browser.gatherUsageStats false
