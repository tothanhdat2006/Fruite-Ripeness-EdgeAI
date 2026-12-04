package vn.edgeai.smartagri

import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.compose.setContent
import androidx.activity.viewModels
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.padding
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.filled.CameraAlt
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.PhotoLibrary
import androidx.compose.material3.Icon
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.Text
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Modifier
import vn.edgeai.smartagri.ui.GalleryBenchmarkScreen
import vn.edgeai.smartagri.ui.HistoryScreen
import vn.edgeai.smartagri.ui.LiveCameraScreen
import vn.edgeai.smartagri.ui.SmartAgriViewModel

class MainActivity : ComponentActivity() {
    private val viewModel: SmartAgriViewModel by viewModels()

    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        setContent {
            MaterialTheme {
                val state by viewModel.uiState.collectAsState()
                var selectedTab by remember { mutableIntStateOf(0) }
                val snackbarHostState = remember { SnackbarHostState() }

                LaunchedEffect(state.statusBanner) {
                    state.statusBanner?.let { msg ->
                        snackbarHostState.showSnackbar(msg)
                        viewModel.clearStatusBanner()
                    }
                }

                Scaffold(
                    snackbarHost = { SnackbarHost(snackbarHostState) },
                    bottomBar = {
                        NavigationBar {
                            NavigationBarItem(
                                selected = selectedTab == 0,
                                onClick = { selectedTab = 0 },
                                icon = { Icon(Icons.Default.CameraAlt, contentDescription = null) },
                                label = { Text("Camera Live") }
                            )
                            NavigationBarItem(
                                selected = selectedTab == 1,
                                onClick = { selectedTab = 1 },
                                icon = { Icon(Icons.Default.PhotoLibrary, contentDescription = null) },
                                label = { Text("Benchmark") }
                            )
                            NavigationBarItem(
                                selected = selectedTab == 2,
                                onClick = { selectedTab = 2 },
                                icon = { Icon(Icons.Default.History, contentDescription = null) },
                                label = { Text("Lịch sử") }
                            )
                        }
                    }
                ) { innerPadding ->
                    Box(modifier = Modifier.padding(innerPadding)) {
                        when (selectedTab) {
                            0 -> LiveCameraScreen(
                                state = state,
                                onCycleBackend = viewModel::cycleBackendMode,
                                onAnalyzeFrame = viewModel::analyzeCameraFrame,
                                onSaveBatch = viewModel::saveLiveBatchToHistory
                            )
                            1 -> GalleryBenchmarkScreen(
                                state = state,
                                onPickImage = viewModel::loadGalleryUri,
                                onNextSample = viewModel::loadNextSampleImage,
                                onRunBenchmark = viewModel::runBackendBenchmarkComparison
                            )
                            else -> HistoryScreen(
                                records = state.history,
                                onClearHistory = viewModel::clearHistory
                            )
                        }
                    }
                }
            }
        }
    }
}
