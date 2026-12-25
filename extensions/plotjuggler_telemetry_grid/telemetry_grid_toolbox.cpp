#include "telemetry_grid_toolbox.hpp"

#include <QFile>
#include <QFileDialog>
#include <QHeaderView>
#include <QLabel>
#include <QTextStream>
#include <QVBoxLayout>
#include <algorithm>

TelemetryGridToolboxWidget::TelemetryGridToolboxWidget(QWidget* parent)
    : QWidget(parent) {
    auto* layout = new QVBoxLayout(this);

    layout->addWidget(new QLabel("Multi-Packet Latest-Value Field Grid (N entries)", this));
    watch_table_ = new QTableWidget(0, 3, this);
    watch_table_->setHorizontalHeaderLabels({"Field", "Latest Value", "Source"});
    watch_table_->horizontalHeader()->setStretchLastSection(true);
    layout->addWidget(watch_table_);

    layout->addWidget(new QLabel("Packet Grid Logger (Bounded Ring-Buffer Multi-Field)", this));
    logger_table_ = new QTableWidget(0, 1, this);
    logger_table_->horizontalHeader()->setStretchLastSection(true);
    layout->addWidget(logger_table_);

    export_csv_btn_ = new QPushButton("Export Grid Logger CSV", this);
    connect(export_csv_btn_, &QPushButton::clicked,
            this, &TelemetryGridToolboxWidget::onExportCsvClicked);
    layout->addWidget(export_csv_btn_);

    ui_timer_.start();
}

void TelemetryGridToolboxWidget::addWatchEntry(
    const QString& packet, const QString& field, const QString& label) {
    GridWatchEntry entry;
    entry.packet_name = packet;
    entry.field_name = field;
    entry.display_label = label.isEmpty() ? (packet + "." + field) : label;
    watch_entries_.push_back(entry);

    const int row = watch_table_->rowCount();
    watch_table_->insertRow(row);
    watch_table_->setItem(row, 0, new QTableWidgetItem(entry.display_label));
    watch_table_->setItem(row, 1, new QTableWidgetItem("<waiting>"));
    watch_table_->setItem(row, 2, new QTableWidgetItem(packet + "." + field));
}

void TelemetryGridToolboxWidget::setLoggerTarget(
    const QString& packet, const QStringList& fields) {
    logger_packet_ = packet;
    logger_fields_ = fields;
    logger_row_count_ = 0;
    logger_ring_.clear();
    logger_table_->setRowCount(0);
    logger_table_->setColumnCount(fields.size());
    logger_table_->setHorizontalHeaderLabels(fields);
}

void TelemetryGridToolboxWidget::setMaxLoggerRows(int max_rows) {
    max_logger_rows_ = std::max(1, max_rows);
    while (static_cast<int>(logger_ring_.size()) > max_logger_rows_) {
        logger_ring_.pop_front();
    }
}

void TelemetryGridToolboxWidget::setUiRefreshIntervalMs(int interval_ms) {
    ui_refresh_interval_ms_ = std::max(0, interval_ms);
}

void TelemetryGridToolboxWidget::onPacketReceived(
    const QString& packet,
    const QStringList& field_names,
    const std::vector<double>& values) {
    const int n = qMin(field_names.size(), static_cast<int>(values.size()));

    // 1. Update Multi-Packet Latest-Value Grid state
    for (int r = 0; r < static_cast<int>(watch_entries_.size()); ++r) {
        if (watch_entries_[r].packet_name != packet) continue;
        for (int i = 0; i < n; ++i) {
            if (field_names[i] == watch_entries_[r].field_name) {
                watch_entries_[r].latest_value = values[i];
                watch_entries_[r].has_value = true;
                ui_dirty_ = true;
            }
        }
    }

    // 2. Append Row to Bounded Ring-Buffer Multi-Field Grid Logger
    if (packet == logger_packet_ && !logger_fields_.isEmpty()) {
        LoggerRow row_data;
        row_data.sample_index = logger_row_count_;
        row_data.cells.reserve(logger_fields_.size());
        for (int c = 0; c < logger_fields_.size(); ++c) {
            QString cell = "-";
            for (int i = 0; i < n; ++i) {
                if (field_names[i] == logger_fields_[c]) {
                    cell = QString("%1.%2[%3]=%4")
                               .arg(packet, logger_fields_[c])
                               .arg(logger_row_count_)
                               .arg(values[i], 0, 'f', 6);
                    break;
                }
            }
            row_data.cells.push_back(cell);
        }
        logger_ring_.push_back(std::move(row_data));
        while (static_cast<int>(logger_ring_.size()) > max_logger_rows_) {
            logger_ring_.pop_front();
        }
        ++logger_row_count_;
        ui_dirty_ = true;
    }

    if (ui_dirty_ && ui_timer_.elapsed() >= ui_refresh_interval_ms_) {
        flushUiUpdates();
        ui_timer_.restart();
    }
}

void TelemetryGridToolboxWidget::flushUiUpdates() {
    for (int r = 0; r < static_cast<int>(watch_entries_.size()); ++r) {
        if (watch_entries_[r].has_value) {
            watch_table_->item(r, 1)->setText(
                QString::number(watch_entries_[r].latest_value, 'f', 6));
        }
    }

    const int visible_rows = std::min(static_cast<int>(logger_ring_.size()), 200);
    const int start_idx = static_cast<int>(logger_ring_.size()) - visible_rows;
    logger_table_->setUpdatesEnabled(false);
    logger_table_->setRowCount(visible_rows);
    for (int r = 0; r < visible_rows; ++r) {
        const auto& row_data = logger_ring_[start_idx + r];
        for (int c = 0; c < row_data.cells.size(); ++c) {
            auto* item = logger_table_->item(r, c);
            if (!item) {
                logger_table_->setItem(r, c, new QTableWidgetItem(row_data.cells[c]));
            } else {
                item->setText(row_data.cells[c]);
            }
        }
    }
    logger_table_->setUpdatesEnabled(true);
    ui_dirty_ = false;
}

bool TelemetryGridToolboxWidget::exportLoggerCsv(const QString& file_path) const {
    if (file_path.isEmpty()) return false;
    QFile file(file_path);
    if (!file.open(QIODevice::WriteOnly | QIODevice::Text)) {
        return false;
    }
    QTextStream out(&file);
    out << "sample_index";
    for (const auto& f : logger_fields_) {
        out << "," << f;
    }
    out << "\n";
    for (const auto& row : logger_ring_) {
        out << row.sample_index;
        for (const auto& cell : row.cells) {
            out << "," << cell;
        }
        out << "\n";
    }
    return true;
}

void TelemetryGridToolboxWidget::onExportCsvClicked() {
    const QString path = QFileDialog::getSaveFileName(
        this, "Export Grid Logger CSV", "grid_logger_export.csv", "CSV Files (*.csv)");
    if (!path.isEmpty()) {
        exportLoggerCsv(path);
    }
}
