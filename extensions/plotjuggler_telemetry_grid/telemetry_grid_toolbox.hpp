#pragma once

#include <QObject>
#include <QWidget>
#include <QTableWidget>
#include <QPushButton>
#include <QStringList>
#include <vector>

// Blueprint header for PlotJuggler 4 ToolboxPlugin (Qt6, ABI v5).
// Compile against PlotJuggler 4 SDK headers on Linux (.so) or Windows (.dll).

struct GridWatchEntry {
    QString packet_name;
    QString field_name;
    QString display_label;
    double latest_value = 0.0;
    bool has_value = false;
};

class TelemetryGridToolboxWidget : public QWidget {
    Q_OBJECT
public:
    explicit TelemetryGridToolboxWidget(QWidget* parent = nullptr);

    void addWatchEntry(const QString& packet, const QString& field, const QString& label);
    void setLoggerTarget(const QString& packet, const QStringList& fields);

    void onPacketReceived(const QString& packet,
                          const QStringList& field_names,
                          const std::vector<double>& values);

private:
    std::vector<GridWatchEntry> watch_entries_;
    QString logger_packet_;
    QStringList logger_fields_;
    int logger_row_count_ = 0;

    QTableWidget* watch_table_ = nullptr;
    QTableWidget* logger_table_ = nullptr;
    QPushButton* export_csv_btn_ = nullptr;
};
