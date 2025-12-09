"""
PATHROUTER.PY - FULL CORRECTED VERSION (COMPLETE, NO CUTS)
Complete AsyncIO implementation with all fixes applied
Ready for production use
"""

import asyncio
import logging
import time
import uuid
import json
from collections import defaultdict, deque
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple, Set, Any
from enum import Enum
from datetime import datetime, timedelta

# ============================================================================
# LOGGING CONFIGURATION
# ============================================================================

logging.basicConfig(
    level=logging.DEBUG,
    format='%(asctime)s [%(levelname)s] %(name)s - %(message)s'
)
log = logging.getLogger("pathrouter_advanced")

# ============================================================================
# ENUMS & CONFIGURATION
# ============================================================================

class RouteDirection(Enum):
    """Direction of translation flow"""
    FORWARD = "forward"
    REVERSE = "reverse"
    BIDIRECTIONAL = "bidirectional"

class LaneStatus(Enum):
    """Lane lifecycle states"""
    CREATED = "created"
    ACTIVE = "active"
    STALLED = "stalled"
    ERROR = "error"
    RECOVERED = "recovered"
    TERMINATED = "terminated"

# Language complexity mapping (linguistic distance)
LANGUAGE_COMPLEXITY = {
    ("en", "hi"): 0.95,  # Very different
    ("en", "es"): 0.40,  # Similar (both Indo-European)
    ("en", "fr"): 0.35,  # Very similar
    ("hi", "es"): 0.85,
    ("hi", "fr"): 0.85,
    ("es", "fr"): 0.45,
}

# ============================================================================
# DATACLASSES
# ============================================================================

@dataclass
class LanguagePairMetrics:
    """Performance metrics for a language pair"""
    pair: str
    total_requests: int = 0
    successful: int = 0
    failed: int = 0
    total_latency_ms: float = 0.0
    min_latency_ms: float = float('inf')
    max_latency_ms: float = 0.0
    cache_hits: int = 0
    error_rate: float = 0.0
    avg_confidence: float = 0.0

    @property
    def success_rate(self) -> float:
        return self.successful / max(1, self.total_requests)

    @property
    def avg_latency_ms(self) -> float:
        return self.total_latency_ms / max(1, self.successful)

@dataclass
class LaneState:
    """State of a translation lane"""
    lane_id: str
    source_lang: str
    target_lang: str
    direction: RouteDirection
    status: LaneStatus = LaneStatus.CREATED
    queue_depth: int = 0
    last_processed_time: float = field(default_factory=time.time)
    created_at: float = field(default_factory=time.time)
    error_count: int = 0
    consecutive_errors: int = 0
    latencies: deque = field(default_factory=lambda: deque(maxlen=100))
    accuracies: deque = field(default_factory=lambda: deque(maxlen=100))
    throughput: float = 0.0
    health_score: float = 100.0
    queue_backpressure: bool = False
    max_queue_depth: int = 100
    async_queue: asyncio.Queue = field(default_factory=lambda: asyncio.Queue(maxsize=100))

    def is_stalled(self, timeout_sec: float = 5.0) -> bool:
        return (time.time() - self.last_processed_time) > timeout_sec

    def is_healthy(self) -> bool:
        return (self.health_score > 30.0 and
                self.status != LaneStatus.ERROR and
                self.consecutive_errors < 5)

    def calculate_health_score(self) -> float:
        """Calculate health score 0-100"""
        score = 100.0
        
        # Latency impact
        if self.latencies:
            avg_lat = sum(self.latencies) / len(self.latencies)
            if avg_lat > 30000:
                score -= 40
            elif avg_lat > 10000:
                score -= 20
        
        # Error rate impact
        error_rate = self.error_count / max(1, 100)
        score -= min(40, error_rate * 100)
        
        # Queue depth impact
        if self.queue_depth > 50:
            score -= 30
        elif self.queue_depth > 20:
            score -= 15
        
        return max(0, score)

    async def put_async(self, item: Any, timeout: float = 5.0) -> bool:
        """Put item in queue asynchronously"""
        try:
            if self.async_queue.full():
                self.queue_backpressure = True
            await asyncio.wait_for(self.async_queue.put(item), timeout=timeout)
            self.queue_depth = self.async_queue.qsize()
            return True
        except asyncio.TimeoutError:
            log.error(f"Lane {self.lane_id} put_async timeout")
            return False

    async def get_async(self, timeout: float = 5.0) -> Tuple[bool, Any]:
        """Get item from queue asynchronously"""
        try:
            item = await asyncio.wait_for(self.async_queue.get(), timeout=timeout)
            self.queue_depth = self.async_queue.qsize()
            if self.queue_depth < 50:
                self.queue_backpressure = False
            return True, item
        except asyncio.TimeoutError:
            return False, None

    def queue_size(self) -> int:
        """Get current queue size"""
        return self.async_queue.qsize()

    async def drain_queue(self):
        """Drain all items from queue"""
        try:
            while not self.async_queue.empty():
                try:
                    self.async_queue.get_nowait()
                except:
                    break
            self.queue_depth = 0
        except Exception as e:
            log.error(f"Error draining queue: {e}")

@dataclass
class SessionState:
    """Complete state of a conversation session"""
    call_id: str
    session_id: str
    participants: Dict[str, str] = field(default_factory=dict)
    active_lanes: Dict[str, LaneState] = field(default_factory=dict)
    context_window: deque = field(default_factory=lambda: deque(maxlen=10))
    route_history: deque = field(default_factory=lambda: deque(maxlen=100))
    speaker_lane_map: Dict[str, str] = field(default_factory=dict)
    language_pair_lanes: Dict[Tuple[str, str], List[str]] = field(default_factory=dict)
    created_at: float = field(default_factory=time.time)
    last_activity: float = field(default_factory=time.time)
    is_active: bool = True

    def is_idle(self, timeout_sec: float = 30.0) -> bool:
        return (time.time() - self.last_activity) > timeout_sec

@dataclass
class ConversationContext:
    """Context of recent utterances"""
    speaker_id: str
    text: str
    language: str
    timestamp: float = field(default_factory=time.time)
    confidence: float = 0.0
    direction_change: bool = False

# ============================================================================
# ADVANCED PATH SELECTOR - ALL ASYNC
# ============================================================================

class AdvancedPathSelector:
    """Intelligent path selection with multiple factors"""

    def __init__(self):
        self.speaker_affinity = defaultdict(lambda: deque(maxlen=20))
        self.language_pair_performance = defaultdict(
            lambda: LanguagePairMetrics("")
        )
        self.path_weights = defaultdict(lambda: {"path_1": 0.5, "path_2": 0.5})
        self.lock = asyncio.Lock()

    async def select_path_intelligent_async(self,
        route_id: str,
        speaker_id: str,
        language_pair: Tuple[str, str],
        session: SessionState,
        context: Dict) -> Tuple[str, float]:
        """Select optimal path"""
        async with self.lock:
            recent_context = list(session.context_window)[-5:] if session.context_window else []
            flow_pattern = await self._detect_flow_pattern_async(recent_context, speaker_id)
            
            factors = {
                'complexity': await self._score_language_complexity_async(language_pair),
                'affinity': await self._score_speaker_affinity_async(speaker_id, language_pair),
                'latency': await self._score_latency_history_async(language_pair),
                'load': await self._score_current_load_async(session),
                'errors': await self._score_error_rates_async(language_pair),
                'context_pattern': await self._score_context_pattern_async(flow_pattern),
            }
            
            path_scores = await self._calculate_path_scores_async(factors)
            best_path = max(path_scores.items(), key=lambda x: x[1])
            
            log.debug(f"Path selection for {language_pair}: {best_path} factors={factors}")
            self.speaker_affinity[speaker_id].append(best_path[0])
            
            return best_path

    async def _score_language_complexity_async(self, language_pair: Tuple[str, str]) -> float:
        """Score based on linguistic distance"""
        await asyncio.sleep(0)
        complexity = LANGUAGE_COMPLEXITY.get(language_pair, 0.7)
        return complexity

    async def _score_speaker_affinity_async(self, speaker_id: str,
        language_pair: Tuple[str, str]) -> float:
        """Keep same speaker on same path"""
        await asyncio.sleep(0)
        if not self.speaker_affinity[speaker_id]:
            return 0.5
        
        path_counts = defaultdict(int)
        for path in self.speaker_affinity[speaker_id]:
            path_counts[path] += 1
        
        if not path_counts:
            return 0.5
        
        most_used = max(path_counts.items(), key=lambda x: x[1])
        return 0.8 if most_used[1] > 5 else 0.5

    async def _score_latency_history_async(self, language_pair: Tuple[str, str]) -> float:
        """Score based on historical latency"""
        await asyncio.sleep(0)
        pair_key = f"{language_pair[0]}_{language_pair[1]}"
        metrics = self.language_pair_performance[pair_key]
        
        if metrics.total_requests < 10:
            return 0.5
        
        avg_lat = metrics.avg_latency_ms
        
        if avg_lat < 100:
            return 1.0
        elif avg_lat < 500:
            return 0.7
        elif avg_lat < 1000:
            return 0.4
        else:
            return 0.1

    async def _score_current_load_async(self, session: SessionState) -> float:
        """Score based on current queue depth"""
        await asyncio.sleep(0)
        if not session.active_lanes:
            return 0.5
        
        total_depth = sum(lane.queue_depth for lane in session.active_lanes.values())
        avg_depth = total_depth / len(session.active_lanes)
        
        if avg_depth < 5:
            return 1.0
        elif avg_depth < 20:
            return 0.7
        elif avg_depth < 50:
            return 0.4
        else:
            return 0.1

    async def _score_error_rates_async(self, language_pair: Tuple[str, str]) -> float:
        """Score based on error rates"""
        await asyncio.sleep(0)
        pair_key = f"{language_pair[0]}_{language_pair[1]}"
        metrics = self.language_pair_performance[pair_key]
        
        if metrics.total_requests == 0:
            return 0.5
        
        error_rate = 1.0 - metrics.success_rate
        
        if error_rate < 0.01:
            return 1.0
        elif error_rate < 0.05:
            return 0.7
        elif error_rate < 0.1:
            return 0.4
        else:
            return 0.1

    async def _calculate_path_scores_async(self, factors: Dict) -> Dict[str, float]:
        """Calculate weighted scores for each path"""
        await asyncio.sleep(0)
        weights = {
            'complexity': 0.15,
            'affinity': 0.30,
            'latency': 0.25,
            'load': 0.20,
            'errors': 0.10,
            'context_pattern': 0.10
        }
        
        base_score = sum(factors.get(k, 0) * weights.get(k, 0)
                        for k in factors.keys())
        
        return {
            'path_1': base_score,
            'path_2': 1.0 - base_score
        }

    async def _detect_flow_pattern_async(self, context: List[ConversationContext],
        speaker_id: str) -> Dict[str, Any]:
        """Detect conversation flow pattern"""
        await asyncio.sleep(0)
        
        if not context:
            return {'direction_changed': False, 'languages': []}
        
        speaker_context = [c for c in context if c.speaker_id == speaker_id]
        
        if len(speaker_context) < 2:
            return {
                'direction_changed': False,
                'languages': [c.language for c in speaker_context],
                'current_language': speaker_context[-1].language if speaker_context else None
            }
        
        recent_lang = speaker_context[-1].language
        prev_lang = speaker_context[-2].language
        
        return {
            'direction_changed': recent_lang != prev_lang,
            'current_language': recent_lang,
            'previous_language': prev_lang,
            'languages': [c.language for c in speaker_context]
        }

    async def _score_context_pattern_async(self, pattern: Dict[str, Any]) -> float:
        """Score path based on context pattern"""
        await asyncio.sleep(0)
        if pattern.get('direction_changed'):
            return 0.2
        return 0.5

    async def record_performance_async(self, language_pair: Tuple[str, str],
        latency_ms: float, accuracy: float, success: bool = True):
        """Record performance metrics"""
        async with self.lock:
            pair_key = f"{language_pair[0]}_{language_pair[1]}"
            metrics = self.language_pair_performance[pair_key]
            
            metrics.pair = pair_key
            metrics.total_requests += 1
            
            if success:
                metrics.successful += 1
                metrics.total_latency_ms += latency_ms
                metrics.min_latency_ms = min(metrics.min_latency_ms, latency_ms)
                metrics.max_latency_ms = max(metrics.max_latency_ms, latency_ms)
            else:
                metrics.failed += 1
            
            metrics.error_rate = 1.0 - metrics.success_rate

# ============================================================================
# CONTEXT ANALYZER - DYNAMIC SPEAKER ROLE INFERENCE
# ============================================================================

class ContextAnalyzer:
    """Analyze conversation flow and predict next actions"""

    def __init__(self):
        self.conversation_history = defaultdict(lambda: deque(maxlen=10))
        self.speaker_profiles = defaultdict(dict)
        self.lock = asyncio.Lock()
        
        self.discourse_markers = {
            'en': ['um', 'uh', 'like', 'you know', 'basically', 'actually'],
            'hi': ['hmm', 'haan', 'matlab', 'aap samjhe'],
            'es': ['este', 'pues', 'venga', 'sabes'],
            'fr': ['alors', 'euh', 'bon', 'voilà']
        }

    async def analyze_conversation_flow_async(self, session: SessionState,
        recent_utterances: List[Dict]) -> Dict:
        """Analyze conversation and predict next actions"""
        async with self.lock:
            await asyncio.sleep(0)
            
            speakers = set()
            languages = set()
            code_mixing = False
            
            for utt in recent_utterances:
                speakers.add(utt.get('speaker_id'))
                languages.add(utt.get('language'))
                
                text = utt.get('text', '')
                if await self._detect_code_mixing_async(text, utt.get('language')):
                    code_mixing = True
            
            speaker_roles = await self._infer_speaker_roles_async(
                session, list(speakers), recent_utterances
            )
            
            topic = await self._detect_topic_async(recent_utterances)
            turn_pattern = await self._analyze_turn_pattern_async(recent_utterances)
            predicted_lang, lang_confidence = (
                await self._predict_next_language_async(recent_utterances)
            )
            
            switch_likelihood = await self._calculate_switch_likelihood_async(
                recent_utterances
            )
            
            direction = await self._recommend_direction_async(
                list(languages), turn_pattern
            )
            
            return {
                'predicted_next_language': predicted_lang,
                'confidence': lang_confidence,
                'speaker_roles': speaker_roles,
                'topic': topic,
                'code_mixing_detected': code_mixing,
                'turn_pattern': turn_pattern,
                'language_switch_likelihood': switch_likelihood,
                'recommended_direction': direction.value,
                'analysis_time': time.time()
            }

    async def _detect_code_mixing_async(self, text: str, language: str) -> bool:
        """Detect if utterance contains code-mixing"""
        await asyncio.sleep(0)
        text_lower = text.lower()
        
        for lang, markers in self.discourse_markers.items():
            if lang != language:
                if any(marker in text_lower for marker in markers):
                    return True
        
        return False

    async def _infer_speaker_roles_async(self, session: SessionState,
        speakers: List[str],
        recent_utterances: List[Dict]) -> Dict[str, str]:
        """Infer speaker roles from patterns"""
        await asyncio.sleep(0)
        roles = {}
        
        for speaker_id in speakers:
            speaker_utterances = [u for u in recent_utterances if u.get('speaker_id') == speaker_id]
            
            if not speaker_utterances:
                roles[speaker_id] = 'participant'
                continue
            
            turn_count = len(speaker_utterances)
            languages_used = set(u.get('language') for u in speaker_utterances)
            
            total_turns = len(recent_utterances)
            turn_percentage = turn_count / max(1, total_turns)
            language_diversity = len(languages_used)
            
            if turn_percentage > 0.6:
                roles[speaker_id] = 'primary_speaker'
            elif turn_percentage < 0.3:
                roles[speaker_id] = 'secondary_speaker'
            else:
                roles[speaker_id] = 'balanced_participant'
            
            if language_diversity > 1 or any(
                await self._detect_code_mixing_async(u.get('text', ''), u.get('language'))
                for u in speaker_utterances
            ):
                roles[speaker_id] = f"{roles[speaker_id]}_multilingual"
        
        return roles

    async def _detect_topic_async(self, utterances: List[Dict]) -> str:
        """Detect conversation topic"""
        await asyncio.sleep(0)
        
        all_words = []
        for utt in utterances:
            text = utt.get('text', '').lower()
            all_words.extend(text.split())
        
        if not all_words:
            return 'general'
        
        word_freq = defaultdict(int)
        for word in all_words:
            if len(word) > 3:
                word_freq[word] += 1
        
        if word_freq:
            top_word = max(word_freq.items(), key=lambda x: x[1])
            topic_map = {
                'hello': 'greeting',
                'help': 'support',
                'issue': 'technical',
                'problem': 'technical',
                'thanks': 'gratitude',
                'time': 'time_related',
                'work': 'work_related'
            }
            return topic_map.get(top_word[0], 'general')
        
        return 'general'

    async def _analyze_turn_pattern_async(self, utterances: List[Dict]) -> str:
        """Analyze speaker turn-taking pattern"""
        await asyncio.sleep(0)
        
        if len(utterances) < 2:
            return 'single_speaker'
        
        speakers = [u.get('speaker_id') for u in utterances]
        unique_speakers = len(set(speakers))
        
        if unique_speakers == 1:
            return 'single_speaker'
        
        transitions = sum(1 for i in range(1, len(speakers)) if speakers[i] != speakers[i-1])
        alternation_ratio = transitions / (len(speakers) - 1) if len(speakers) > 1 else 0
        
        if alternation_ratio > 0.7:
            return 'alternating'
        elif alternation_ratio > 0.3:
            return 'mostly_alternating'
        else:
            return 'turn_blocks'

    async def _predict_next_language_async(self, utterances: List[Dict]) -> Tuple[str, float]:
        """Predict next language"""
        await asyncio.sleep(0)
        
        if not utterances:
            return 'en', 0.5
        
        last_utt = utterances[-1]
        last_lang = last_utt.get('language', 'en')
        
        languages = [u.get('language') for u in utterances[-5:]]
        
        if len(set(languages)) > 1:
            for lang in languages[::-1]:
                if lang != last_lang:
                    return lang, 0.7
        
        return last_lang, 0.6

    async def _calculate_switch_likelihood_async(self, utterances: List[Dict]) -> float:
        """Calculate likelihood of language switch"""
        await asyncio.sleep(0)
        
        if len(utterances) < 2:
            return 0.0
        
        languages = [u.get('language') for u in utterances[-5:]]
        
        if len(set(languages)) == 1:
            return 0.2
        
        switches = sum(1 for i in range(1, len(languages)) if languages[i] != languages[i-1])
        return min(1.0, switches / len(languages))

    async def _recommend_direction_async(self, languages: List[str],
        turn_pattern: str) -> RouteDirection:
        """Recommend routing direction"""
        await asyncio.sleep(0)
        
        unique_langs = set(languages)
        
        if len(unique_langs) < 2:
            return RouteDirection.FORWARD
        
        if turn_pattern == 'alternating':
            return RouteDirection.BIDIRECTIONAL
        elif turn_pattern == 'turn_blocks':
            return RouteDirection.BIDIRECTIONAL
        else:
            return RouteDirection.FORWARD

# ============================================================================
# LANE MANAGER - ALL ASYNC
# ============================================================================

class LaneManager:
    """Manage lane lifecycle with proper async operations"""

    def __init__(self):
        self.lanes: Dict[str, LaneState] = {}
        self.lock = asyncio.Lock()
        self.monitoring_enabled = False
        self.lane_monitors: Dict[str, asyncio.Task] = {}
        self.backpressure_channels: Dict[str, asyncio.Queue] = defaultdict(lambda: asyncio.Queue())
        self.lane_load_info: Dict[str, Dict] = {}

    async def add_lane_async(self, lane: LaneState) -> bool:
        """Add lane asynchronously"""
        async with self.lock:
            if lane.lane_id in self.lanes:
                log.warning(f"Lane {lane.lane_id} already exists")
                return False
            
            self.lanes[lane.lane_id] = lane
            self.lane_load_info[lane.lane_id] = {
                'queue_depth': 0,
                'health_score': 100.0,
                'last_update': time.time()
            }
            
            log.info(f"✅ Lane created: {lane.lane_id} ({lane.source_lang}→{lane.target_lang})")
            return True

    async def record_latency_async(self, lane_id: str, latency_ms: float):
        """Record latency asynchronously"""
        async with self.lock:
            if lane_id not in self.lanes:
                return
            
            lane = self.lanes[lane_id]
            lane.latencies.append(latency_ms)
            lane.last_processed_time = time.time()
            lane.health_score = lane.calculate_health_score()

    async def record_error_async(self, lane_id: str):
        """Record error asynchronously"""
        async with self.lock:
            if lane_id not in self.lanes:
                return
            
            lane = self.lanes[lane_id]
            lane.error_count += 1
            lane.consecutive_errors += 1
            
            if lane.consecutive_errors >= 5:
                lane.status = LaneStatus.ERROR
            
            lane.health_score = lane.calculate_health_score()

    async def manage_lane_lifecycle_async(self, lane_id: str, config):
        """Manage lane lifecycle with proper async state transitions"""
        if lane_id not in self.lanes:
            return
        
        lane = self.lanes[lane_id]
        
        try:
            while lane.status != LaneStatus.TERMINATED:
                await asyncio.sleep(config.lane_monitor_interval_sec if config else 1.0)
                
                async with self.lock:
                    lane.health_score = lane.calculate_health_score()
                    
                    if lane.is_stalled(config.lane_stall_timeout_sec if config else 5.0):
                        if lane.status != LaneStatus.STALLED:
                            log.warning(f"⚠️ Lane {lane_id} is stalled")
                            lane.status = LaneStatus.STALLED
                            await self._attempt_recovery_async(lane, config)
                    
                    elif lane.status == LaneStatus.ERROR and lane.consecutive_errors < 5:
                        lane.status = LaneStatus.RECOVERED
                        lane.consecutive_errors = 0
                        log.info(f"✅ Lane {lane_id} recovered")
                    
                    self.lane_load_info[lane_id] = {
                        'queue_depth': lane.queue_depth,
                        'health_score': lane.health_score,
                        'last_update': time.time(),
                        'status': lane.status.value
                    }
        
        except asyncio.CancelledError:
            log.info(f"Lane monitoring cancelled for {lane_id}")
        except Exception as e:
            log.exception(f"Error managing lane {lane_id}: {e}")

    async def _attempt_recovery_async(self, lane: LaneState, config):
        """Attempt to recover a stalled lane"""
        await asyncio.sleep(0)
        log.info(f"🔄 Attempting recovery for lane {lane.lane_id}")
        
        await lane.drain_queue()
        lane.consecutive_errors = 0

    async def rebalance_lanes_async(self, session: SessionState):
        """Rebalance work between lanes if needed"""
        async with self.lock:
            if len(session.active_lanes) < 2:
                return
            
            depths = [(lid, lane.queue_depth) for lid, lane in session.active_lanes.items()]
            
            if not depths:
                return
            
            max_depth = max(d[1] for d in depths)
            min_depth = min(d[1] for d in depths)
            
            if max_depth > 0 and min_depth > 0 and (max_depth / min_depth) > 2.0:
                log.info(f"🔄 Lane imbalance detected: max={max_depth}, min={min_depth}")
                
                for lane_id in session.active_lanes:
                    if session.active_lanes[lane_id].queue_depth > 50:
                        await self.backpressure_channels[lane_id].put({
                            'type': 'slow_down',
                            'reason': 'queue_depth_high'
                        })

# ============================================================================
# METRICS AGGREGATOR
# ============================================================================

class MetricsAggregator:
    """Aggregate performance metrics"""
    
    def __init__(self):
        self.metrics = defaultdict(lambda: LanguagePairMetrics(""))
        self.lock = asyncio.Lock()

    async def record_metric_async(self, pair: str, latency_ms: float, success: bool = True):
        """Record metric asynchronously"""
        async with self.lock:
            metric = self.metrics[pair]
            metric.total_requests += 1
            
            if success:
                metric.successful += 1
                metric.total_latency_ms += latency_ms
            else:
                metric.failed += 1

    def get_metrics(self) -> Dict[str, Dict]:
        """Get all metrics"""
        return {
            pair: {
                'total': m.total_requests,
                'successful': m.successful,
                'failed': m.failed,
                'success_rate': m.success_rate,
                'avg_latency_ms': m.avg_latency_ms
            }
            for pair, m in self.metrics.items()
        }

# ============================================================================
# ERROR RECOVERY MANAGER
# ============================================================================

class ErrorRecoveryManager:
    """Manage error recovery"""
    
    def __init__(self, router):
        self.router = router
        self.lock = asyncio.Lock()
        self.error_count = defaultdict(int)
        self.max_retries = 3

    async def handle_error_async(self, call_id: str, error: Exception):
        """Handle error and attempt recovery"""
        async with self.lock:
            self.error_count[call_id] += 1
            
            if self.error_count[call_id] > self.max_retries:
                log.error(f"Max retries exceeded for {call_id}")
                return False
            
            log.info(f"Attempting recovery for {call_id} (attempt {self.error_count[call_id]})")
            return True

    def reset_error_count(self, call_id: str):
        """Reset error count"""
        self.error_count[call_id] = 0

# ============================================================================
# ASYNC SESSION MANAGER
# ============================================================================

class AsyncSessionManager:
    """Manage async sessions"""
    
    def __init__(self, config=None):
        self.sessions = {}
        self.config = config
        self.lock = asyncio.Lock()

    async def create_session_async(self, call_id: str, participants: Dict[str, str]) -> str:
        """Create session asynchronously"""
        async with self.lock:
            session_id = f"session_{uuid.uuid4().hex[:12]}"
            self.sessions[call_id] = {
                'session_id': session_id,
                'participants': participants,
                'created_at': time.time()
            }
            return session_id

    async def get_session_async(self, call_id: str) -> Optional[Dict]:
        """Get session"""
        async with self.lock:
            return self.sessions.get(call_id)

    async def delete_session_async(self, call_id: str):
        """Delete session"""
        async with self.lock:
            self.sessions.pop(call_id, None)

# ============================================================================
# ADVANCED PATH ROUTER - FULLY ASYNC
# ============================================================================

class AdvancedPathRouter:
    """Main PathRouter with all fixes applied"""

    def __init__(self, max_sessions: int = 1000, config=None):
        self.max_sessions = max_sessions
        self.config = config
        self.lock = asyncio.Lock()
        
        # Initialize components (all async-safe)
        self.path_selector = AdvancedPathSelector()
        self.context_analyzer = ContextAnalyzer()
        self.lane_manager = LaneManager()
        self.session_manager = AsyncSessionManager(config)
        self.metrics_aggregator = MetricsAggregator()
        self.error_recovery = ErrorRecoveryManager(self)
        
        # Session storage
        self.sessions: Dict[str, SessionState] = {}
        
        # Cleanup
        self.running = True
        self.cleanup_task = None
        
        log.info("AdvancedPathRouter initialized (FULLY ASYNC)")

    async def create_session_async(self, call_id: str,
        participants_languages: Dict[str, str]) -> str:
        """Create new session asynchronously"""
        async with self.lock:
            if len(self.sessions) >= self.max_sessions:
                log.warning(f"Max sessions reached ({self.max_sessions}), cleaning up idle sessions")
                
                idle_sessions = [
                    cid for cid, sess in self.sessions.items()
                    if sess.is_idle(120.0)
                ]
                
                for cid in idle_sessions:
                    del self.sessions[cid]
            
            session_id = f"session_{uuid.uuid4().hex[:12]}"
            
            session = SessionState(
                call_id=call_id,
                session_id=session_id,
                participants=participants_languages
            )
            
            self.sessions[call_id] = session
            self.session_manager.sessions[call_id] = session
            
            log.info(f"✅ Session created: {session_id} for {call_id}")
            return session_id

    async def get_session_async(self, call_id: str) -> Optional[SessionState]:
        """Get session asynchronously"""
        async with self.lock:
            return self.sessions.get(call_id)

    async def reset_session_async(self, call_id: str) -> None:
        """Reset session asynchronously"""
        async with self.lock:
            if call_id in self.sessions:
                session = self.sessions[call_id]
                
                # Drain all lanes
                for lane in session.active_lanes.values():
                    await lane.drain_queue()
                
                session.active_lanes.clear()
                log.info(f"✅ Session reset: {call_id}")

    async def determine_dynamic_route_async(self, call_id: str,
        speaker_id: str,
        source_lang: str,
        target_lang: str,
        context: Optional[Dict] = None) -> Dict:
        """Determine route using all intelligent components"""
        
        session = await self.get_session_async(call_id)
        
        if not session:
            log.error(f"No session for {call_id}")
            return {}
        
        async with self.lock:
            current_direction = (source_lang, target_lang)
            
            if session.route_history:
                last_route = session.route_history[-1]
                previous_direction = (last_route.get('source_lang', 'en'),
                                    last_route.get('target_lang', 'en'))
                
                if previous_direction != current_direction:
                    log.info(f"🔄 Direction change: {previous_direction} → {current_direction}")
                    
                    new_lane = LaneState(
                        lane_id=f"lane_{uuid.uuid4().hex[:8]}",
                        source_lang=source_lang,
                        target_lang=target_lang,
                        direction=RouteDirection.FORWARD
                    )
                    
                    session.active_lanes[new_lane.lane_id] = new_lane
                    await self.lane_manager.add_lane_async(new_lane)
                    
                    lane_for_route = new_lane
                    log.info(f"✅ New lane created: {new_lane.lane_id}")
                else:
                    lane_for_route = None
            else:
                lane_for_route = None
            
            # Select path
            path_name, confidence = await self.path_selector.select_path_intelligent_async(
                f"route_{uuid.uuid4().hex[:8]}",
                speaker_id,
                (source_lang, target_lang),
                session,
                context or {}
            )
            
            # Create route info
            route_info = {
                'route_id': f"route_{uuid.uuid4().hex[:8]}",
                'call_id': call_id,
                'speaker_id': speaker_id,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'direction': RouteDirection.FORWARD.value,
                'selected_path': path_name,
                'path_confidence': confidence,
                'lane_id': lane_for_route.lane_id if lane_for_route else None,
                'timestamp': time.time()
            }
            
            session.route_history.append(route_info)
            session.last_activity = time.time()
            
            return route_info

    # ✅ FIX #1 & #2: Synchronous wrapper methods
    
    def create_session(self, call_id: str, participants_languages: Dict[str, str]) -> str:
        """Synchronous wrapper for create_session_async"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                # If loop is already running, use run_coroutine_threadsafe
                future = asyncio.run_coroutine_threadsafe(
                    self.create_session_async(call_id, participants_languages),
                    loop
                )
                return future.result(timeout=5.0)
            else:
                return loop.run_until_complete(
                    self.create_session_async(call_id, participants_languages)
                )
        except Exception as e:
            log.error(f"create_session failed: {e}")
            session_id = f"session_{uuid.uuid4().hex[:8]}"
            
            session = SessionState(
                call_id=call_id,
                session_id=session_id,
                participants=participants_languages
            )
            
            self.sessions[call_id] = session
            return session_id

    def reset_session(self, call_id: str) -> None:
        """Synchronous wrapper for reset_session_async"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                asyncio.run_coroutine_threadsafe(
                    self.reset_session_async(call_id),
                    loop
                )
            else:
                loop.run_until_complete(self.reset_session_async(call_id))
        except Exception as e:
            log.error(f"reset_session failed: {e}")
            
            if call_id in self.sessions:
                del self.sessions[call_id]

    def get_session(self, call_id: str) -> Optional[SessionState]:
        """Get session synchronously"""
        return self.sessions.get(call_id)

    def check_route_health(self, call_id: str) -> Dict:
        """Check route health synchronously"""
        session = self.sessions.get(call_id)
        
        if not session:
            return {'status': 'session_not_found', 'call_id': call_id}
        
        return {
            'status': 'ok' if session.is_active else 'inactive',
            'call_id': call_id,
            'active_lanes': len(session.active_lanes),
            'last_activity': time.time() - session.last_activity
        }

    def get_session_debug_info(self, call_id: str) -> Dict:
        """Get debug info synchronously"""
        session = self.sessions.get(call_id)
        
        if not session:
            return {'call_id': call_id, 'status': 'not_found'}
        
        return {
            'call_id': call_id,
            'session_id': session.session_id,
            'participants': session.participants,
            'active_lanes': len(session.active_lanes),
            'is_active': session.is_active,
            'is_idle': session.is_idle(30.0)
        }

    def get_all_metrics(self) -> Dict:
        """Get all metrics synchronously"""
        return {
            'active_sessions': len(self.sessions),
            'status': 'operational',
            'timestamp': time.time(),
            'metrics': self.metrics_aggregator.get_metrics()
        }

    def determine_dynamic_route(self, call_id: str, speaker_id: str,
        source_lang: str, target_lang: str, context: Optional[Dict] = None) -> Dict:
        """Synchronous wrapper for determine_dynamic_route_async"""
        try:
            loop = asyncio.get_event_loop()
            if loop.is_running():
                future = asyncio.run_coroutine_threadsafe(
                    self.determine_dynamic_route_async(call_id, speaker_id, source_lang, target_lang, context),
                    loop
                )
                return future.result(timeout=5.0)
            else:
                return loop.run_until_complete(
                    self.determine_dynamic_route_async(call_id, speaker_id, source_lang, target_lang, context)
                )
        except Exception as e:
            log.error(f"determine_dynamic_route failed: {e}")
            return {
                'route_id': f"route_{uuid.uuid4().hex[:8]}",
                'call_id': call_id,
                'speaker_id': speaker_id,
                'source_lang': source_lang,
                'target_lang': target_lang,
                'error': str(e)
            }

# ============================================================================
# HELPER FUNCTIONS
# ============================================================================

def get_route_for_segment(pathrouter, call_id: str, segment: Any) -> Dict:
    """Get routing info for a segment from STT"""
    
    if not pathrouter:
        return {'error': 'No pathrouter instance', 'route_id': None}
    
    try:
        session = pathrouter.get_session(call_id)
        
        if not session:
            log.warning(f"Session not found: {call_id}")
            return {'error': 'Session not found', 'route_id': None}
        
        # Infer target language from other participants
        target_lang = 'en'
        source_lang = getattr(segment, 'language', 'en')
        
        for speaker_id, lang in session.participants.items():
            if lang != source_lang:
                target_lang = lang
                break
        
        # Get route
        route_info = pathrouter.determine_dynamic_route(
            call_id=call_id,
            speaker_id=getattr(segment, 'speaker_id', 'speaker'),
            source_lang=source_lang,
            target_lang=target_lang
        )
        
        log.debug(f"Route for {getattr(segment, 'speaker_id', 'speaker')}: {source_lang}→{target_lang}")
        return route_info
    
    except Exception as e:
        log.error(f"Error getting route for segment: {e}")
        return {'error': str(e), 'route_id': None}

# ============================================================================
# EXPORTS
# ============================================================================

PathRouter = AdvancedPathRouter
get_translation_route = get_route_for_segment

__all__ = [
    'AdvancedPathRouter',
    'PathRouter',
    'AdvancedPathSelector',
    'ContextAnalyzer',
    'LaneManager',
    'AsyncSessionManager',
    'MetricsAggregator',
    'ErrorRecoveryManager',
    'LaneState',
    'SessionState',
    'RouteDirection',
    'LaneStatus',
    'LanguagePairMetrics',
    'ConversationContext',
    'get_route_for_segment',
    'get_translation_route'
]

if __name__ == "__main__":
    log.info("PathRouter module loaded successfully")