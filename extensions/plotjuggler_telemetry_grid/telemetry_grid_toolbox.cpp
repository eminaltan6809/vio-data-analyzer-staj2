#include "telemetry_grid_toolbox.hpp"

#include <QHeaderView>
#include <QLabel>
#include <QVBoxLayout>

TelemetryGridToolboxWidget::TelemetryGridToolboxWidget(QWidget* parent)
    : QWidget(parent) {
    auto* layout = new QVBoxLayout(this);

    layout->addWidget(new QLabel("Multi-Packet Latest-Value Field Grid (N entries)", this));
    watch_table_ = new QTableWidget(0, 3, this);
    watch_table_->setHorizontalHeaderLabels({"Field", "Latest Value", "Source"});
    watch_table_->horizontalHeader()->setStretchLastSection(true);
    layout->addWidget(watch_table_);

    layout->addWidget(new QLabel("Packet Grid Logger (Append-Mode Multi-Field)", this));
    logger_table_ = new QTableWidget(0, 1, this);
    logger_table_->horizontalHeader()->setStretchLastSection(true);
    layout->addWidget(logger_table_);

    export_csv_btn_ = new QPushButton("Export Grid Logger CSV", this);
    layout->addWidget(export_csv_btn_);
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
    logger_table_->setRowCount(0);
    logger_table_->setColumnCount(fields.size());
    logger_table_->setHorizontalHeaderLabels(fields);
}

void TelemetryGridToolboxWidget::onPacketReceived(
    const QString& packet,
    const QStringList& field_names,
    const std::vector<double>& values) {
    const int n = qMin(field_names.size(), static_cast<int>(values.size()));

    // 1. Update Multi-Packet Latest-Value Grid
    for (int r = 0; r < static_cast<int>(watch_entries_.size()); ++r) {
        if (watch_entries_[r].packet_name != packet) continue;
        for (int i = 0; i < n; ++i) {
            if (field_names[i] == watch_entries_[r].field_name) {
                watch_entries_[r].latest_value = values[i];
                watch_entries_[r].has_value = true;
                watch_table_->item(r, 1)->setText(QString::number(values[i], 'f', 6));
            }
        }
    }

    // 2. Append Row to Single-Packet Multi-Field Grid Logger
    if (packet == logger_packet_ && !logger_fields_.isEmpty()) {
        const int row = logger_table_->rowCount();
        logger_table_->insertRow(row);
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
            logger_table_->setItem(row, c, new QTableWidgetItem(cell));
        }
        ++logger_row_count_;
    }
}
