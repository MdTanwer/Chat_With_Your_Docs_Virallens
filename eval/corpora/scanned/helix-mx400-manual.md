# Helix Sensor Node MX-400 Hardware Operations Manual (OCR Extract)

Document Code: HLX-MAN-400-REV3 | OCR Confidence: 96.4%

## 1. Environmental Operating Limits

The Helix Sensor Node MX-400 industrial telemetry gateway operates reliably within an ambient temperature range of -20°C to 65°C and relative humidity between 10% and 85% non-condensing. Continuous operation above 65°C triggers automatic thermal throttling after 120 seconds to protect the FPGA telemetry core.

Power supply input must remain between 18V DC and 36V DC (nominal 24V DC). Connecting an AC mains supply or exceeding 40V DC voids the 3-year hardware warranty immediately.

<!-- page break -->

## 2. Diagnostic LED & Radio Specifications

| LED Pattern | Subsystem State | Required Operator Action | Max Recovery Window |
| :--- | :--- | :--- | :--- |
| Solid Green | Normal telemetry sync | None required | N/A |
| Amber Blink (2 Hz) | Buffer queue >= 80% | Check LoRaWAN gateway uplink | 15 minutes |
| Red Rapid (5 Hz) | Watchdog CRC fault | Power-cycle unit via SW2 toggle | 5 minutes |

Field firmware updates require signed SHA-256 `.fwbin` packages transmitted over TLS 1.3 or local USB-C maintenance mode. Unauthenticated OTA flashing is blocked by the hardware root-of-trust fuse.
