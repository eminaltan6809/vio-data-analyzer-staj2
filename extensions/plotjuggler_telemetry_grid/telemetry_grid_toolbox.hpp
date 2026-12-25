#pragma once

#include <QObject>
#include <QWidget>
#include <QTableWidget>
#include <QPushButton>
#include <QStringList>
#include <QElapsedTimer>
#include <deque>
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

struct LoggerRow {
    int sample_index = 0;
    QStringList cells;
};

class TelemetryGridToolboxWidget : public QWidget {
    Q_OBJECT
public:
    explicit TelemetryGridToolboxWidget(QWidget* parent = nullptr);

    void addWatchEntry(const QString& packet, const QString& field, const QString& label);
    void setLoggerTarget(const QString& packet, const QStringList& fields);
    void setMaxLoggerRows(int max_rows);
    void setUiRefreshIntervalMs(int interval_ms);

    void onPacketReceived(const QString& packet,
                          const QStringList& field_names,
                          const std::vector<double>& values);

    bool exportLoggerCsv(const QString& file_path) const;

public slots:
    void onExportCsvClicked();

private:
    void flushUiUpdates();

    std::vector<GridWatchEntry> watch_entries_;
    QString logger_packet_;
    QStringList logger_fields_;
    int logger_row_count_ = 0;
    int max_logger_rows_ = 5000;
    int ui_refresh_interval_ms_ = 50;  // 20 Hz UI refresh cap for 200+ Hz streams

    std::deque<LoggerRow> logger_ring_;
    bool ui_dirty_ = false;
    QElapsedTimer ui_timer_;

    QTableWidget* watch_table_ = nullptr;
    QTableWidget* logger_table_ = nullptr;
    QPushButton* export_csv_btn_ = nullptr;
};
