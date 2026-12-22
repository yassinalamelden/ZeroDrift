"""Issue #15: send constructed router log messages to the server's router feed, to try it without a router.

    python -m app.web.server --syslog --router-ip 127.0.0.1 --set wifi.router.port=5514    # terminal 1
    python scripts/send_test_syslog.py --port 5514                                         # terminal 2

The messages are made up here, in the usual syslog layouts (RFC 3164 and 5424, and one without a header). They are
NOT the format of any real router: Wi-Fi devices joining and leaving, one device dropped many times in a row, DHCP
leases, failed logins to the admin page and a scan warning. Addresses come from ranges that are never used on real
networks (RFC 5737 documentation IPs, locally administered MACs).
"""
import argparse
import random
import socket
import time

MACS = [f"02:00:5e:10:00:{i:02x}" for i in (1, 2, 3, 4, 5)]
OUTSIDE = "203.0.113.66"


def messages(rng: random.Random) -> list[str]:
    out = []
    stamp = lambda: f"{time.strftime('%b')} {time.localtime().tm_mday:2d} {time.strftime('%H:%M:%S')}"  # noqa: E731  (RFC 3164: day padded with a space)
    for i, mac in enumerate(MACS):
        out.append(f"<134>{stamp()} HomeGateway wlan: STA {mac} associated with SSID HomeNet (band 2.4G)")
        out.append(f"<134>{stamp()} HomeGateway dhcpd: DHCPACK on 192.0.2.{20 + i} to {mac}")
    for _ in range(12):  # one device keeps dropping off
        out.append(f"<132>{stamp()} HomeGateway wlan: STA {MACS[2]} disassociated, reason 8 (leaving BSS)")
        out.append(f"<134>{stamp()} HomeGateway wlan: STA {MACS[2]} associated with SSID HomeNet (band 2.4G)")
    for _ in range(3):
        out.append(f"<1{rng.choice('23')}>1 {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} HomeGateway web - - - "
                   f"Login failed for user admin from {OUTSIDE}: wrong password")
    out.append(f"<132>{stamp()} HomeGateway firewall: Port scan attack detected from {OUTSIDE}, packets dropped")
    out.append("WAN link up, PPPoE session established")  # some firmware sends no header at all
    out.append(f"<134>{stamp()} HomeGateway wlan: STA {MACS[4]} deauthenticated by AP (inactivity)")
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Send constructed router log messages over UDP syslog")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=514)
    parser.add_argument("--gap", type=float, default=0.05, help="seconds between messages")
    args = parser.parse_args()
    lines = messages(random.Random(0))
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        for line in lines:
            s.sendto(line.encode(), (args.host, args.port))
            time.sleep(args.gap)
    print(f"sent {len(lines)} constructed messages to {args.host}:{args.port}")


if __name__ == "__main__":
    main()
