import pytest
import asyncio
import logging
import time
from datetime import datetime
from typing import Dict, List

from pathrouter_fixed import (
    AdvancedPathRouter,
    AdvancedPathSelector,
    ContextAnalyzer,
    LaneManager,
    LaneState,
    SessionState,
    RouteDirection,
    LaneStatus,
)

from pathrouter_integration import (
    STTPathRouterAdapter,
    MTPathRouterAdapter
)

# ============================================================================
# LOGGING
# ============================================================================

logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s [%(levelname)s] %(name)s - %(message)s'
)

log = logging.getLogger("pathrouter_tests")

# ============================================================================
# BASIC TESTS
# ============================================================================

class TestAdvancedPathRouter:
    """Test core PathRouter functionality"""

    @pytest.mark.asyncio
    async def test_create_session(self):
        """Test session creation"""
        router = AdvancedPathRouter()
        session_id = await router.create_session_async(
            "test_call_1",
            {"speaker_A": "en", "speaker_B": "hi"}
        )

        assert session_id is not None
        assert session_id.startswith("session_")

        session = await router.get_session_async("test_call_1")
        assert session is not None
        assert session.call_id == "test_call_1"
        assert session.participants == {"speaker_A": "en", "speaker_B": "hi"}

    @pytest.mark.asyncio
    async def test_determine_dynamic_route(self):
        """Test dynamic route determination"""
        router = AdvancedPathRouter()
        await router.create_session_async(
            "test_call_2",
            {"speaker_A": "en", "speaker_B": "hi"}
        )

        route = await router.determine_dynamic_route_async(
            "test_call_2",
            "speaker_A",
            "en",
            "hi"
        )

        assert route is not None
        assert "lane_id" in route
        assert "path" in route
        assert "confidence" in route

        session = await router.get_session_async("test_call_2")
        assert len(session.active_lanes) == 1
        assert len(session.route_history) == 1

    @pytest.mark.asyncio
    async def test_lane_state_queue_operations(self):
        """Test LaneState queue put/get operations"""
        lane = LaneState("lane_1", "en", "hi", RouteDirection.FORWARD)

        # Test put
        success = await lane.put_async("item_1", timeout=1.0)
        assert success is True
        assert lane.queue_depth == 1

        # Test get
        success, item = await lane.get_async(timeout=1.0)
        assert success is True
        assert item == "item_1"
        assert lane.queue_depth == 0

    @pytest.mark.asyncio
    async def test_context_analyzer_basic(self):
        """Test context analyzer"""
        analyzer = ContextAnalyzer()
        session = SessionState(call_id="test", session_id="sess_1")

        utterances = [
            {"speaker_id": "A", "text": "hello", "language": "en"},
            {"speaker_id": "B", "text": "namaste", "language": "hi"}
        ]

        analysis = await analyzer.analyze_conversation_flow_async(
            session, utterances
        )

        assert analysis is not None
        assert "predicted_next_language" in analysis
        assert "speaker_roles" in analysis
        assert "turn_pattern" in analysis

    @pytest.mark.asyncio
    async def test_path_selector_scoring(self):
        """Test path selection scoring"""
        selector = AdvancedPathSelector()
        session = SessionState(call_id="test", session_id="sess_1")
        session.participants = {"A": "en", "B": "hi"}

        path, confidence = await selector.select_path_intelligent_async(
            "route_1",
            "A",
            ("en", "hi"),
            session,
            {}
        )

        assert path in ["path_1", "path_2"]
        assert 0 <= confidence <= 1.0

# ============================================================================
# DIRECTION CHANGE TESTS
# ============================================================================

class TestDirectionChanges:
    """Test handling of direction changes in routing"""

    @pytest.mark.asyncio
    async def test_direction_change_creates_new_lane(self):
        """Direction change should create a new lane"""
        router = AdvancedPathRouter()
        await router.create_session_async(
            "test_call_3",
            {"speaker_A": "en", "speaker_B": "hi"}
        )

        # First route: en -> hi
        route1 = await router.determine_dynamic_route_async(
            "test_call_3", "speaker_A", "en", "hi"
        )

        lane_id_1 = route1["lane_id"]

        # Second route: hi -> en (opposite direction)
        route2 = await router.determine_dynamic_route_async(
            "test_call_3", "speaker_A", "hi", "en"
        )

        lane_id_2 = route2["lane_id"]

        # Should have created a new lane
        assert lane_id_1 != lane_id_2

        session = await router.get_session_async("test_call_3")
        assert len(session.active_lanes) == 2

    @pytest.mark.asyncio
    async def test_same_direction_reuses_lane(self):
        """Same direction should reuse existing lane"""
        router = AdvancedPathRouter()
        await router.create_session_async(
            "test_call_4",
            {"speaker_A": "en", "speaker_B": "hi"}
        )

        # First route: en -> hi
        route1 = await router.determine_dynamic_route_async(
            "test_call_4", "speaker_A", "en", "hi"
        )

        lane_id_1 = route1["lane_id"]

        # Second route: same direction en -> hi
        route2 = await router.determine_dynamic_route_async(
            "test_call_4", "speaker_A", "en", "hi"
        )

        lane_id_2 = route2["lane_id"]

        # Should reuse same lane
        assert lane_id_1 == lane_id_2

        session = await router.get_session_async("test_call_4")
        assert len(session.active_lanes) == 1

# ============================================================================
# BIDIRECTIONAL MAPPING TESTS
# ============================================================================

class TestBidirectionalMapping:
    """Test speaker-lane mapping and language pair tracking"""

    @pytest.mark.asyncio
    async def test_speaker_lane_mapping(self):
        """Test speaker to lane mapping"""
        router = AdvancedPathRouter()
        await router.create_session_async(
            "test_call_5",
            {"speaker_A": "en", "speaker_B": "hi"}
        )

        await router.determine_dynamic_route_async(
            "test_call_5", "speaker_A", "en", "hi"
        )

        session = await router.get_session_async("test_call_5")
        assert "speaker_A" in session.speaker_lane_map

        lane_id = session.speaker_lane_map["speaker_A"]
        assert lane_id in session.active_lanes

    @pytest.mark.asyncio
    async def test_language_pair_lanes_tracking(self):
        """Test language pair to lanes mapping"""
        router = AdvancedPathRouter()
        await router.create_session_async(
            "test_call_6",
            {"speaker_A": "en", "speaker_B": "hi"}
        )

        await router.determine_dynamic_route_async(
            "test_call_6", "speaker_A", "en", "hi"
        )

        session = await router.get_session_async("test_call_6")
        pair = ("en", "hi")

        assert pair in session.language_pair_lanes
        assert len(session.language_pair_lanes[pair]) > 0

# ============================================================================
# LANE MANAGER TESTS
# ============================================================================

class TestLaneManager:
    """Test lane lifecycle management"""

    @pytest.mark.asyncio
    async def test_add_lane(self):
        """Test adding a lane"""
        manager = LaneManager()
        lane = LaneState("lane_1", "en", "hi", RouteDirection.FORWARD)

        success = await manager.add_lane_async(lane)
        assert success is True

        # Try adding same lane again
        success = await manager.add_lane_async(lane)
        assert success is False  # Already exists

    @pytest.mark.asyncio
    async def test_record_latency(self):
        """Test recording latency metrics"""
        manager = LaneManager()
        lane = LaneState("lane_1", "en", "hi", RouteDirection.FORWARD)

        await manager.add_lane_async(lane)
        await manager.record_latency_async("lane_1", 100.0)
        await manager.record_latency_async("lane_1", 150.0)

        assert len(lane.latencies) == 2

    @pytest.mark.asyncio
    async def test_record_error(self):
        """Test recording errors"""
        manager = LaneManager()
        lane = LaneState("lane_1", "en", "hi", RouteDirection.FORWARD)

        await manager.add_lane_async(lane)
        await manager.record_error_async("lane_1")

        assert lane.error_count == 1
        assert lane.consecutive_errors == 1

# ============================================================================
# ✅ FIX #4: CONTEXT ANALYZER TESTS - CODE-MIXING DETECTION
# ============================================================================

class TestContextAnalyzer:
    """Test context analysis and pattern detection"""

    @pytest.mark.asyncio
    async def test_detect_code_mixing(self):
        """Test code-mixing detection"""
        analyzer = ContextAnalyzer()

        # Test 1: Pure English (not mixed)
        is_mixed = await analyzer._detect_code_mixing_async(
            "Hello, how are you doing today?", "en"
        )
        assert is_mixed is False, "Pure English should not be detected as mixed"

        # Test 2: English + Hindi (MIXED)
        is_mixed = await analyzer._detect_code_mixing_async(
            "Hello नमस्ते how are you", "en"
        )
        assert is_mixed is True, "English+Hindi should be detected as mixed"

        # Test 3: Pure Hindi (not mixed)
        is_mixed = await analyzer._detect_code_mixing_async(
            "नमस्ते, आप कैसे हैं?", "hi"
        )
        assert is_mixed is False, "Pure Hindi should not be detected as mixed"

        # Test 4: English + Hindi with more Hindi
        is_mixed = await analyzer._detect_code_mixing_async(
            "acha तो मैं जाता हूँ okay bye", "hi"
        )
        assert is_mixed is True, "Mixed text should be detected"

        log.info("✅ All code-mixing tests PASSED")

    @pytest.mark.asyncio
    async def test_turn_pattern_detection(self):
        """Test turn-taking pattern detection"""
        analyzer = ContextAnalyzer()

        # Test 1: Alternating pattern (A→B→A→B)
        alternating = [
            {"speaker_id": "A", "text": "Hello"},
            {"speaker_id": "B", "text": "Hi"},
            {"speaker_id": "A", "text": "How are you?"},
            {"speaker_id": "B", "text": "Good, thanks"},
        ]
        pattern = await analyzer._analyze_turn_pattern_async(alternating)
        assert pattern == 'alternating', f"Expected alternating, got {pattern}"

        # Test 2: Clustered pattern (A→A→A→B→B→B)
        clustered = [
            {"speaker_id": "A", "text": "Hello"},
            {"speaker_id": "A", "text": "How are you?"},
            {"speaker_id": "A", "text": "Tell me more"},
            {"speaker_id": "B", "text": "Sure"},
            {"speaker_id": "B", "text": "Here's the info"},
            {"speaker_id": "B", "text": "Hope this helps"},
        ]
        pattern = await analyzer._analyze_turn_pattern_async(clustered)
        assert pattern == 'clustered', f"Expected clustered, got {pattern}"

        log.info("✅ All turn-pattern tests PASSED")

    @pytest.mark.asyncio
    async def test_speaker_role_inference(self):
        """Test speaker role inference"""
        analyzer = ContextAnalyzer()
        session = SessionState(call_id="test", session_id="sess_1")

        utterances = [
            {"speaker_id": "A", "text": "Hello there"},
            {"speaker_id": "A", "text": "How are you?"},
            {"speaker_id": "A", "text": "Tell me about yourself"},
            {"speaker_id": "B", "text": "OK"},
        ]

        roles = await analyzer._infer_speaker_roles_async(
            session, ["A", "B"], utterances
        )

        assert roles["A"] == 'primary_speaker', "A should be primary (most utterances)"
        assert roles["B"] == 'respondent', "B should be respondent"

        log.info("✅ All role-inference tests PASSED")

    @pytest.mark.asyncio
    async def test_code_mixing_detection(self):
        """Test code-mixing detection with actual mixed text"""
        analyzer = ContextAnalyzer()
        
        # Test 1: Pure English (not mixed)
        is_mixed = await analyzer._detect_code_mixing_async(
            "Hello, how are you doing today?", "en"
        )
        assert is_mixed is False, "Pure English should not be detected as mixed"
        
        # Test 2: English + Hindi (MIXED)
        is_mixed = await analyzer._detect_code_mixing_async(
            "Hello नमस्ते how are you", "en"
        )
        assert is_mixed is True, "English+Hindi should be detected as mixed"
        
        # Test 3: Pure Hindi (not mixed)
        is_mixed = await analyzer._detect_code_mixing_async(
            "नमस्ते, आप कैसे हैं?", "hi"
        )
        assert is_mixed is False, "Pure Hindi should not be detected as mixed"
        
        # Test 4: English + Hindi with more Hindi
        is_mixed = await analyzer._detect_code_mixing_async(
            "acha तो मैं जाता हूँ okay bye", "hi"
        )
        assert is_mixed is True, "Mixed text should be detected"
        
        log.info("✅ All code-mixing tests PASSED")

# ============================================================================
# HIGH THROUGHPUT LOAD TESTS
# ============================================================================

class TestHighThroughputLoadScenarios:
    """Stress test PathRouter with 100+ concurrent sessions"""

    @pytest.mark.asyncio
    async def test_100_concurrent_sessions_1000_routes(self):
        """
        Stress test: 100 sessions, 10 routes per session = 1000 routes
        Should complete in <30 seconds
        """
        router = AdvancedPathRouter(max_sessions=200)

        async def create_and_route(call_id):
            """Create session and generate 10 routes"""
            await router.create_session_async(
                call_id,
                {"speaker_A": "en", "speaker_B": "hi"}
            )

            routes = await asyncio.gather(*[
                router.determine_dynamic_route_async(
                    call_id,
                    f"speaker_{i % 2}",
                    "en" if i % 2 == 0 else "hi",
                    "hi" if i % 2 == 0 else "en"
                )
                for i in range(10)
            ])

            return len(routes)

        start = time.time()
        results = await asyncio.gather(*[
            create_and_route(f"call_{i}")
            for i in range(100)
        ])

        elapsed = time.time() - start
        throughput = sum(results) / elapsed if elapsed > 0 else 0

        assert sum(results) == 1000
        assert elapsed < 30, f"Should handle 1000 routes in <30s, took {elapsed:.2f}s"

        log.info(f"✅ 1000 routes in {elapsed:.2f}s = {throughput:.0f} routes/sec")

    @pytest.mark.asyncio
    async def test_rapid_language_switching(self):
        """Speaker switches languages every utterance"""
        router = AdvancedPathRouter()
        call_id = "test_rapid_switch"

        await router.create_session_async(call_id, {"A": "en"})

        routes = []

        for i in range(20):
            source_lang = "en" if i % 2 == 0 else "hi"
            target_lang = "hi" if i % 2 == 0 else "en"

            route = await router.determine_dynamic_route_async(
                call_id, "A", source_lang, target_lang
            )

            routes.append(route)

        assert len(routes) == 20
        assert all(r is not None for r in routes)

        log.info(f"✅ Rapid switching: {len(routes)} routes handled correctly")

    @pytest.mark.asyncio
    async def test_queue_backpressure(self):
        """Lane queue fills up (backpressure scenario)"""
        lane = LaneState("lane_1", "en", "hi", RouteDirection.FORWARD)

        # Fill queue to max
        for i in range(100):
            success = await lane.put_async(f"item_{i}", timeout=1.0)
            assert success, f"Put failed at item {i}"

        # Next put should timeout (backpressure!)
        success = await lane.put_async("overflow_item", timeout=0.5)
        assert success is False, "Should fail due to queue full"

        # Queue should have backpressure flag set
        assert lane.queue_backpressure is True

        log.info("✅ Queue backpressure detected and handled correctly")

# ============================================================================
# ✅ FIX #5: END-TO-END INTEGRATION TESTS
# ============================================================================

class TestE2EIntegration:
    """Full end-to-end integration tests"""

    @pytest.mark.asyncio
    async def test_full_stt_to_mt_pipeline(self):
        """
        Full end-to-end test: STT → PathRouter → MT
        
        Simulates real conversation:
        1. Speaker A speaks in English
        2. STT transcribes with ASR
        3. PathRouter determines route
        4. MT configures parameters
        5. Speaker B responds in Hindi
        6. Process repeats
        """
        
        # Setup
        pathrouter = AdvancedPathRouter(max_sessions=10)
        stt_adapter = STTPathRouterAdapter(pathrouter)
        mt_adapter = MTPathRouterAdapter(pathrouter)
        context_analyzer = ContextAnalyzer()
        
        call_id = "e2e_test_multilingual_1"
        
        log.info(f"Starting E2E test for call {call_id}")
        
        # Create session with 2 multilingual participants
        await pathrouter.create_session_async(
            call_id,
            {
                "speaker_A": "en",      # English speaker
                "speaker_B": "hi"       # Hindi speaker
            }
        )
        log.info("✅ Session created")
        
        # ═══════════════════════════════════════════════════════════════════
        # TURN 1: Speaker A speaks English
        # ═══════════════════════════════════════════════════════════════════
        
        asr_result_a = {
            'speaker_id': 'speaker_A',
            'language': 'en',
            'text': 'Hello, how are you doing today?',
            'confidence': 0.92,
            'timestamp': str(datetime.now())
        }
        
        # Step 1: STT enrichment (adds route info)
        enriched_a = await stt_adapter.adapt_asr_result_async(asr_result_a, call_id)
        assert enriched_a['route_info'] is not None
        assert enriched_a['target_language'] == 'hi'
        log.info(f"✅ STT enrichment: {asr_result_a['text'][:30]}... → Target: {enriched_a['target_language']}")
        
        # Step 2: MT configuration (adapts beam size, etc.)
        config_a = await mt_adapter.get_mt_config_async(
            enriched_a['route_info'],
            enriched_a['stt_quality_score'],
            code_mixing_detected=False
        )
        assert 0 < config_a['beam_size'] <= 10
        log.info(f"✅ MT config: beam_size={config_a['beam_size']}, temperature={config_a['temperature']}")
        
        # Step 3: Context analysis (detects patterns)
        context = await context_analyzer.analyze_conversation_flow_async(
            await pathrouter.get_session_async(call_id),
            [asr_result_a]
        )
        assert context is not None
        log.info(f"✅ Context analysis: predicted_next_lang={context['predicted_next_language']}")
        
        # ═══════════════════════════════════════════════════════════════════
        # TURN 2: Speaker B speaks Hindi
        # ═══════════════════════════════════════════════════════════════════
        
        asr_result_b = {
            'speaker_id': 'speaker_B',
            'language': 'hi',
            'text': 'नमस्ते, मैं बिल्कुल ठीक हूँ, धन्यवाद!',
            'confidence': 0.88,
            'timestamp': str(datetime.now())
        }
        
        # Step 1: STT enrichment
        enriched_b = await stt_adapter.adapt_asr_result_async(asr_result_b, call_id)
        assert enriched_b['route_info'] is not None
        assert enriched_b['target_language'] == 'en'
        log.info(f"✅ STT enrichment: Hindi text → Target: {enriched_b['target_language']}")
        
        # Step 2: MT configuration
        config_b = await mt_adapter.get_mt_config_async(
            enriched_b['route_info'],
            enriched_b['stt_quality_score'],
            code_mixing_detected=False
        )
        assert 0 < config_b['beam_size'] <= 10
        log.info(f"✅ MT config: beam_size={config_b['beam_size']}")
        
        # Step 3: Feedback loop
        cycle_data = {
            'call_id': call_id,
            'stt_result': enriched_a,
            'mt_result': {'confidence': 0.91},
            'latency_ms': 450
        }
        
        log.info("✅ Pipeline test COMPLETED successfully!")
        
        # Verify session has lanes
        session = await pathrouter.get_session_async(call_id)
        assert len(session.active_lanes) > 0
        log.info(f"✅ Lanes created: {len(session.active_lanes)}")
        
        # Cleanup
        await pathrouter.shutdown_async()

    @pytest.mark.asyncio
    async def test_rapid_language_switching_e2e(self):
        """
        Test rapid language switching in E2E pipeline.
        
        Simulates speaker rapidly switching languages:
        - Turn 1: English
        - Turn 2: Hindi
        - Turn 3: English
        - Turn 4: Hindi
        """
        
        pathrouter = AdvancedPathRouter(max_sessions=10)
        stt_adapter = STTPathRouterAdapter(pathrouter)
        
        call_id = "e2e_test_rapid_switch"
        await pathrouter.create_session_async(call_id, {"speaker_A": "en", "speaker_B": "hi"})
        
        languages = ['en', 'hi', 'en', 'hi', 'en']
        texts = [
            "Hello there",
            "नमस्ते दोस्त",
            "How's everything?",
            "सब ठीक है",
            "Great!"
        ]
        
        for i, (lang, text) in enumerate(zip(languages, texts)):
            asr_result = {
                'speaker_id': 'speaker_A',
                'language': lang,
                'text': text,
                'confidence': 0.90,
                'timestamp': str(datetime.now())
            }
            
            enriched = await stt_adapter.adapt_asr_result_async(asr_result, call_id)
            assert enriched['route_info'] is not None
            
            log.info(f"  Turn {i+1}: {lang} → {enriched['target_language']}")
        
        session = await pathrouter.get_session_async(call_id)
        assert len(session.active_lanes) >= 2  # At least 2 lanes for bidirectional
        
        log.info(f"✅ Rapid switching test PASSED with {len(session.active_lanes)} lanes")
        await pathrouter.shutdown_async()

if __name__ == "__main__":
    pytest.main([__file__, "-v", "-s"])