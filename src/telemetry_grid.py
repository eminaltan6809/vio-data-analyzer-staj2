"""
Multi-Packet Field Grid & Packet Grid Logger module for VIO Data Analyzer.

Implements two extensible telemetry inspection structures:
1. ``MultiPacketFieldGrid`` (Latest-Value Watch Grid):
   Maintains N user-configurable ``(packet_name, field_path)`` entries across
   heterogeneous packets, displaying the most recent value for each field in a
   unified grid (e.g. ``timestamp`` from one packet alongside ``ivme`` from another).
2. ``PacketGridLogger`` (Append-Mode Multi-Field Grid Logger):
   Subscribes to a target packet and logs K configured fields row-by-row as
   packets arrive:
   ``ivme_paketi.ivme_x[0] | ivme_paketi.ivme_y[0] | ivme_paketi.ivme_z[0]``
   ``ivme_paketi.ivme_x[1] | ivme_paketi.ivme_y[1] | ivme_paketi.ivme_z[1]``
   with ASCII rendering, DataFrame export, and CSV / JSONL persistence.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Iterable

import pandas as pd


def _extract_field_value(payload: dict[str, Any], field_path: str) -> Any:
    """
    Extract a value from a packet dictionary using flat keys, dotted paths
    (e.g. ``"accel.x"``), or list indexing (e.g. ``"accel[0]"``).
    """
    if field_path in payload:
        return payload[field_path]

    current: Any = payload
    for part in field_path.split("."):
        if "[" in part and part.endswith("]"):
            key, idx_str = part[:-1].split("[", 1)
            if key:
                if not isinstance(current, dict) or key not in current:
                    raise KeyError(field_path)
                current = current[key]
            idx = int(idx_str)
            current = current[idx]
        else:
            if not isinstance(current, dict) or part not in current:
                raise KeyError(field_path)
            current = current[part]
    return current


@dataclass
class GridEntrySpec:
    """Configuration for one row in ``MultiPacketFieldGrid``."""

    packet_name: str
    field_path: str
    label: str = ""
    unit: str = ""
    precision: int = 6
    latest_value: Any = None
    last_packet_time: float | None = None
    update_count: int = 0

    def display_name(self) -> str:
        return self.label if self.label else f"{self.packet_name}.{self.field_path}"


class MultiPacketFieldGrid:
    """
    Extensible N-row grid holding the latest values of fields from multiple packets.

    Example
    -------
    >>> grid = MultiPacketFieldGrid()
    >>> grid.add_entry("zaman_paketi", "timestamp", label="timestamp", unit="s")
    >>> grid.add_entry("ivme_paketi", "ivme_z", label="ivme", unit="m/s^2")
    >>> grid.ingest_packet("zaman_paketi", {"timestamp": 1.005})
    >>> grid.ingest_packet("ivme_paketi", {"ivme_z": 9.812})
    """

    def __init__(self, entries: Iterable[tuple[str, str, str, str]] | None = None) -> None:
        self._entries: list[GridEntrySpec] = []
        if entries:
            for item in entries:
                pkt, fld = item[0], item[1]
                lbl = item[2] if len(item) > 2 else ""
                unit = item[3] if len(item) > 3 else ""
                self.add_entry(pkt, fld, label=lbl, unit=unit)

    def add_entry(
        self,
        packet_name: str,
        field_path: str,
        label: str = "",
        unit: str = "",
        precision: int = 6,
    ) -> GridEntrySpec:
        """Add a new ``(packet_name, field_path)`` watch entry to the grid."""
        if not packet_name or not field_path:
            raise ValueError("packet_name and field_path must be non-empty strings.")
        spec = GridEntrySpec(
            packet_name=packet_name,
            field_path=field_path,
            label=label,
            unit=unit,
            precision=precision,
        )
        self._entries.append(spec)
        return spec

    def remove_entry(self, label_or_index: str | int) -> bool:
        """Remove an entry by integer index or display label."""
        if isinstance(label_or_index, int):
            if 0 <= label_or_index < len(self._entries):
                self._entries.pop(label_or_index)
                return True
            return False
        for i, entry in enumerate(self._entries):
            if entry.display_name() == label_or_index or entry.field_path == label_or_index:
                self._entries.pop(i)
                return True
        return False

    @property
    def entries(self) -> list[GridEntrySpec]:
        return list(self._entries)

    def ingest_packet(
        self,
        packet_name: str,
        payload: dict[str, Any],
        packet_time: float | None = None,
    ) -> int:
        """
        Update all grid entries subscribed to ``packet_name``.

        Returns the number of grid entries updated by this packet.
        """
        updated = 0
        for entry in self._entries:
            if entry.packet_name != packet_name:
                continue
            try:
                val = _extract_field_value(payload, entry.field_path)
            except (KeyError, IndexError, TypeError, ValueError):
                continue
            entry.latest_value = val
            entry.last_packet_time = packet_time
            entry.update_count += 1
            updated += 1
        return updated

    def snapshot_dataframe(self) -> pd.DataFrame:
        """Return the current grid state as a Pandas DataFrame."""
        rows = [
            {
                "label": e.display_name(),
                "packet": e.packet_name,
                "field": e.field_path,
                "latest_value": e.latest_value,
                "unit": e.unit,
                "updates": e.update_count,
                "last_packet_time": e.last_packet_time,
            }
            for e in self._entries
        ]
        return pd.DataFrame(rows)

    def render_ascii(self) -> str:
        """Render the latest-value grid as a clean pipe-separated ASCII table."""
        if not self._entries:
            return "(MultiPacketFieldGrid is empty)"

        formatted_rows: list[tuple[str, str, str]] = []
        for e in self._entries:
            name = e.display_name()
            if e.latest_value is None:
                val_str = "<waiting>"
            elif isinstance(e.latest_value, float):
                val_str = f"{e.latest_value:.{e.precision}f}"
            else:
                val_str = str(e.latest_value)
            unit_str = f" {e.unit}" if e.unit else ""
            formatted_rows.append((name, f"{val_str}{unit_str}", f"{e.packet_name}.{e.field_path}"))

        col1_w = max(len("Field"), max(len(r[0]) for r in formatted_rows))
        col2_w = max(len("Latest Value"), max(len(r[1]) for r in formatted_rows))
        col3_w = max(len("Source"), max(len(r[2]) for r in formatted_rows))

        header = f"{'Field':<{col1_w}} | {'Latest Value':<{col2_w}} | {'Source':<{col3_w}}"
        sep = f"{'-' * col1_w}-+-{'-' * col2_w}-+-{'-' * col3_w}"
        lines = [header, sep]
        for name, val_s, src in formatted_rows:
            lines.append(f"{name:<{col1_w}} | {val_s:<{col2_w}} | {src:<{col3_w}}")
        return "\n".join(lines)


@dataclass
class GridLoggerRow:
    """One logged packet arrival row in ``PacketGridLogger``."""

    index: int
    packet_name: str
    values: dict[str, Any] = field(default_factory=dict)


class PacketGridLogger:
    """
    Append-mode multi-field logger for a single packet type.

    Each time ``packet_name`` arrives, logs all configured ``fields`` as a new
    indexed row:
    ``ivme_paketi.ivme_x[0] | ivme_paketi.ivme_y[0] | ivme_paketi.ivme_z[0]``
    """

    def __init__(
        self,
        packet_name: str,
        fields: Iterable[str],
        max_rows: int | None = None,
        precision: int = 6,
    ) -> None:
        if not packet_name:
            raise ValueError("packet_name must be non-empty.")
        field_list = [str(f).strip() for f in fields if str(f).strip()]
        if not field_list:
            raise ValueError("At least one field must be configured for PacketGridLogger.")

        self.packet_name = packet_name
        self._fields: list[str] = field_list
        self.precision = precision
        self._total_logged = 0
        self._rows: deque[GridLoggerRow] = deque(maxlen=max_rows)

    @property
    def fields(self) -> list[str]:
        return list(self._fields)

    def add_field(self, field_path: str) -> None:
        """Dynamically add another field from ``packet_name`` to be logged."""
        f = str(field_path).strip()
        if f and f not in self._fields:
            self._fields.append(f)

    def ingest_packet(self, packet_name: str, payload: dict[str, Any]) -> bool:
        """
        Log configured fields when ``packet_name`` matches.

        Returns ``True`` if a row was appended, ``False`` if packet name did not match.
        """
        if packet_name != self.packet_name:
            return False

        row_values: dict[str, Any] = {}
        for f in self._fields:
            try:
                row_values[f] = _extract_field_value(payload, f)
            except (KeyError, IndexError, TypeError, ValueError):
                row_values[f] = None

        self._rows.append(
            GridLoggerRow(
                index=self._total_logged,
                packet_name=self.packet_name,
                values=row_values,
            )
        )
        self._total_logged += 1
        return True

    def __len__(self) -> int:
        return len(self._rows)

    def to_dataframe(self) -> pd.DataFrame:
        """Return all logged rows as a Pandas DataFrame."""
        records = []
        for row in self._rows:
            rec: dict[str, Any] = {"row_index": row.index}
            for f in self._fields:
                rec[f"{self.packet_name}.{f}"] = row.values.get(f)
            records.append(rec)
        return pd.DataFrame(records)

    def render_ascii(self, max_display_rows: int | None = None) -> str:
        """
        Render logged rows in the exact ``packet.field[idx]`` multi-column grid format.
        """
        if not self._rows:
            return f"(PacketGridLogger[{self.packet_name}] has 0 logged rows)"

        rows_to_show = list(self._rows)
        if max_display_rows is not None and len(rows_to_show) > max_display_rows:
            rows_to_show = rows_to_show[-max_display_rows:]

        cell_rows: list[list[str]] = []
        for row in rows_to_show:
            cells: list[str] = []
            for f in self._fields:
                val = row.values.get(f)
                if val is None:
                    val_str = "None"
                elif isinstance(val, float):
                    val_str = f"{val:.{self.precision}f}"
                else:
                    val_str = str(val)
                cells.append(f"{self.packet_name}.{f}[{row.index}]={val_str}")
            cell_rows.append(cells)

        col_widths = [
            max(len(r[c]) for r in cell_rows) for c in range(len(self._fields))
        ]
        lines = [
            " | ".join(f"{r[c]:<{col_widths[c]}}" for c in range(len(self._fields)))
            for r in cell_rows
        ]
        return "\n".join(lines)

    def export_csv(self, output_path: str | Path) -> Path:
        """Export the logged grid to CSV."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        self.to_dataframe().to_csv(out, index=False)
        return out

    def export_jsonl(self, output_path: str | Path) -> Path:
        """Export the logged grid to JSON Lines."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for row in self._rows:
                record = {"index": row.index, "packet": row.packet_name, "fields": row.values}
                fh.write(json.dumps(record) + "\n")
        return out


def simulate_imu_packet_stream(
    df: pd.DataFrame,
    max_samples: int | None = None,
) -> list[tuple[str, dict[str, Any]]]:
    """
    Convert an IMU DataFrame into heterogeneous telemetry packets
    (``zaman_paketi``, ``ivme_paketi``, ``jiroskop_paketi``) for testing and demos.
    """
    sub_df = df.iloc[:max_samples] if max_samples is not None else df
    packets: list[tuple[str, dict[str, Any]]] = []
    for _, row in sub_df.iterrows():
        t = float(row["timestamp"])
        packets.append(("zaman_paketi", {"timestamp": t}))
        packets.append(
            (
                "ivme_paketi",
                {
                    "timestamp": t,
                    "ivme_x": float(row["ax"]),
                    "ivme_y": float(row["ay"]),
                    "ivme_z": float(row["az"]),
                },
            )
        )
        packets.append(
            (
                "jiroskop_paketi",
                {
                    "timestamp": t,
                    "gyro_x": float(row["gx"]),
                    "gyro_y": float(row["gy"]),
                    "gyro_z": float(row["gz"]),
                },
            )
        )
    return packets
