package vn.edgeai.smartagri.domain

import android.content.Context
import org.json.JSONArray
import org.json.JSONObject
import java.io.File

/**
 * Local JSON-backed scan history repository in app filesDir (no external DB overhead).
 */
class ScanHistoryRepository(context: Context) {
    private val file = File(context.filesDir, "scan_history.json")

    fun loadAll(): List<ScanRecord> {
        if (!file.exists()) return emptyList()
        return runCatching {
            val arr = JSONArray(file.readText())
            (0 until arr.length()).map { idx ->
                val o = arr.getJSONObject(idx)
                ScanRecord(
                    timestampMs = o.getLong("timestampMs"),
                    totalCount = o.getInt("totalCount"),
                    ripeCount = o.getInt("ripeCount"),
                    unripeCount = o.getInt("unripeCount"),
                    overripeCount = o.getInt("overripeCount"),
                    rottenCount = o.getInt("rottenCount"),
                    backend = o.getString("backend"),
                    totalMs = o.getDouble("totalMs"),
                    summaryText = o.getString("summaryText")
                )
            }.sortedByDescending { it.timestampMs }
        }.getOrDefault(emptyList())
    }

    fun append(record: ScanRecord) {
        val current = loadAll().take(49).toMutableList()
        current.add(0, record)
        val arr = JSONArray()
        for (r in current) {
            arr.put(JSONObject().apply {
                put("timestampMs", r.timestampMs)
                put("totalCount", r.totalCount)
                put("ripeCount", r.ripeCount)
                put("unripeCount", r.unripeCount)
                put("overripeCount", r.overripeCount)
                put("rottenCount", r.rottenCount)
                put("backend", r.backend)
                put("totalMs", r.totalMs)
                put("summaryText", r.summaryText)
            })
        }
        file.writeText(arr.toString())
    }

    fun clear() {
        if (file.exists()) file.delete()
    }
}
