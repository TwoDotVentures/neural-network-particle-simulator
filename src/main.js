import './style.css';
import * as THREE from 'three';
import { Hands } from '@mediapipe/hands';
import { Camera } from '@mediapipe/camera_utils';

// --- Configuration ---
const CONFIG = {
    particleCount: 15000, // Dense cube
    cubeSize: 200,
    color: 0x00FF41, // Matrix Green
    maxExpansion: 4.0, // Max scale factor
    minDistance: 0.05, // Hands touching (normalized)
    maxDistance: 0.8, // Hands wide apart (normalized)
    elasticity: 0.1, // Lerp factor for smooth movement
    idleRotationSpeed: 0.005
};

// --- Globals ---
let scene, camera, renderer;
let cubeGroup, particles, particleGeo, originalPositions;
let handDistance = 0;
let targetScale = 1;
let currentScale = 1;
let rotationVelocityY = 0;
let previousHandX = {}; // Object to store {Left: x, Right: x}
let previousHandDistance = 0;
let claspTimer = 0;
let stopSignTimer = 0;
let isFrozen = false;
let isHandDetected = false;
let wasPinching = false;
let pinchStartDistance = 0;
let pinchStartScale = 1;
let handsInstance;
let cameraInstance;

// --- Initialization ---
function init() {
    // 1. Scene Setup
    scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000);
    // Add some fog for depth
    scene.fog = new THREE.FogExp2(0x000000, 0.0005);

    // 2. Camera
    camera = new THREE.PerspectiveCamera(75, window.innerWidth / window.innerHeight, 1, 5000);
    camera.position.z = 1000;

    // 3. Renderer
    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(window.innerWidth, window.innerHeight);
    renderer.setPixelRatio(window.devicePixelRatio);
    document.body.appendChild(renderer.domElement);

    // 4. Particles (The Cube)
    createParticles();

    // 5. MediaPipe Hands Setup
    setupMediaPipe();

    // 6. Event Listeners
    window.addEventListener('resize', onWindowResize);

    // 7. Start Loop
    animate();
}

function createParticles() {
    cubeGroup = new THREE.Group();
    scene.add(cubeGroup);

    particleGeo = new THREE.BufferGeometry();
    const positions = [];
    const colors = [];

    const colorObj = new THREE.Color(CONFIG.color);

    // Create a perfect cube of particles
    for (let i = 0; i < CONFIG.particleCount; i++) {
        const x = (Math.random() - 0.5) * CONFIG.cubeSize;
        const y = (Math.random() - 0.5) * CONFIG.cubeSize;
        const z = (Math.random() - 0.5) * CONFIG.cubeSize;

        positions.push(x, y, z);

        // Slight color variation for depth
        colors.push(colorObj.r, colorObj.g, colorObj.b);
    }

    particleGeo.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
    particleGeo.setAttribute('color', new THREE.Float32BufferAttribute(colors, 3));

    // Store original positions isn't strictly needed for group transform, 
    // but good to keep if we want individual particle effects later.
    originalPositions = positions.slice();

    // Material
    const material = new THREE.PointsMaterial({
        size: 3,
        vertexColors: true,
        blending: THREE.AdditiveBlending,
        depthTest: false,
        transparent: true,
        opacity: 0.8
    });

    particles = new THREE.Points(particleGeo, material);
    cubeGroup.add(particles);

    // --- Create Connections (Neural Network Lines) ---
    // Connect a subset of particles to their nearest neighbors
    const linePositions = [];
    const connectCount = 2000; // Only connect the first N particles for performance
    const maxConnDist = 35; // Max distance to connect
    const maxConnections = 3; // Max connections per particle

    for (let i = 0; i < connectCount; i++) {
        const x1 = positions[i * 3];
        const y1 = positions[i * 3 + 1];
        const z1 = positions[i * 3 + 2];

        let connections = 0;

        // Check against other particles (brute force on subset is okay-ish, but let's limit search range)
        // Optimization: only check next M particles to avoid N^2
        for (let j = i + 1; j < connectCount; j++) {
            const x2 = positions[j * 3];
            const y2 = positions[j * 3 + 1];
            const z2 = positions[j * 3 + 2];

            const distSq = (x1 - x2) ** 2 + (y1 - y2) ** 2 + (z1 - z2) ** 2;

            if (distSq < maxConnDist * maxConnDist) {
                linePositions.push(x1, y1, z1);
                linePositions.push(x2, y2, z2);
                connections++;
                if (connections >= maxConnections) break;
            }
        }
    }

    const lineGeo = new THREE.BufferGeometry();
    lineGeo.setAttribute('position', new THREE.Float32BufferAttribute(linePositions, 3));

    const lineMat = new THREE.LineBasicMaterial({
        color: CONFIG.color,
        transparent: true,
        opacity: 0.15,
        blending: THREE.AdditiveBlending,
        depthTest: false
    });

    const lines = new THREE.LineSegments(lineGeo, lineMat);
    cubeGroup.add(lines);
}

function setupMediaPipe() {
    const videoElement = document.getElementById('input-video');

    // In a local build, we need to point to the wasm files.
    // For simplicity in this setup, we will still use the CDN for the locateFile
    // or we can copy them to public. Using CDN for assets is easier for a quick start
    // even with a local build, to avoid complex asset copying config.
    handsInstance = new Hands({
        locateFile: (file) => {
            return `https://cdn.jsdelivr.net/npm/@mediapipe/hands/${file}`;
        }
    });

    handsInstance.setOptions({
        maxNumHands: 2,
        modelComplexity: 1,
        minDetectionConfidence: 0.5,
        minTrackingConfidence: 0.5
    });

    handsInstance.onResults(onHandsResults);

    cameraInstance = new Camera(videoElement, {
        onFrame: async () => {
            await handsInstance.send({ image: videoElement });
        },
        width: 640,
        height: 480
    });

    cameraInstance.start()
        .then(() => {
            document.getElementById('loading').style.display = 'none';
        })
        .catch(err => {
            console.error("Camera error:", err);
            document.getElementById('loading').innerText = "CAMERA ERROR - CHECK PERMISSIONS";
        });
}

function onHandsResults(results) {
    // Update detection state
    if (results.multiHandLandmarks && results.multiHandLandmarks.length > 0) {
        isHandDetected = true;
    } else {
        isHandDetected = false;
        previousHandX = {};
        previousHandDistance = 0;
        return;
    }

    // --- Stop Sign Gesture (Freeze) ---
    // DISABLED: Too many false positives with resting hands
    /*
    let stopSignDetected = false;
    for (let i = 0; i < results.multiHandLandmarks.length; i++) {
        if (isOpenPalm(results.multiHandLandmarks[i])) {
            stopSignDetected = true;
            break;
        }
    }
    
    // Debounce: require stop sign for multiple frames
    if (stopSignDetected) {
        stopSignTimer++;
        console.log('Stop sign detected, timer:', stopSignTimer);
    } else {
        if (stopSignTimer > 0) {
            console.log('Stop sign lost, resetting timer from', stopSignTimer);
        }
        stopSignTimer = 0;
    }
    
    // Only freeze after holding stop sign for 2 frames (~33ms at 60fps)
    if (stopSignTimer > 2) {
        if (!isFrozen) {
            console.log('🛑 STOP SIGN confirmed! Freezing cube...');
            isFrozen = true;
        }
        // Lock current state - don't process any other gestures
        return;
    }
    */

    // --- Expansion Logic (Infinite Pinch) ---
    // Requires 2 hands
    if (results.multiHandLandmarks.length === 2) {
        const hand1 = results.multiHandLandmarks[0][9];
        const hand2 = results.multiHandLandmarks[1][9];
        const dist = Math.sqrt(Math.pow(hand1.x - hand2.x, 2) + Math.pow(hand1.y - hand2.y, 2));


        // --- Expansion Logic (Infinite Pinch) ---
        const pinching1 = isPinch(results.multiHandLandmarks[0]);
        const pinching2 = isPinch(results.multiHandLandmarks[1]);

        // --- Explosion/Implosion Gestures ---
        // Only trigger if NOT pinching (precise control)
        if (previousHandDistance > 0 && !pinching1 && !pinching2) {
            const velocity = dist - previousHandDistance;

            console.log('Gesture check - velocity:', velocity.toFixed(4), 'dist:', dist.toFixed(3));

            // EXPLOSION: Hands move apart quickly to large distance
            if (velocity > 0.15 && dist > 0.4) {
                // Trigger DRAMATIC expansion - 5x current size
                const explosionScale = currentScale * 5.0;
                targetScale = Math.max(targetScale, explosionScale);

                console.log('💥 EXPLOSION! Expanding from', currentScale.toFixed(2), 'to', explosionScale.toFixed(2));

                // Add rotation impulse for dramatic effect
                rotationVelocityY += 0.1;
            }

            // IMPLOSION: Hands move together quickly from large distance
            if (velocity < -0.08 && previousHandDistance > 0.4) {
                // Trigger DRAMATIC contraction - shrink to scale 2.2
                targetScale = 2.2;

                console.log('💫 IMPLOSION! Contracting from', currentScale.toFixed(2), 'to 2.20');

                // Add opposite rotation impulse
                rotationVelocityY -= 0.1;
            }
        }
        previousHandDistance = dist;

        if (pinching1 && pinching2) {
            if (!wasPinching) {
                wasPinching = true;
                pinchStartDistance = dist;
                pinchStartScale = targetScale;
            }
            const delta = dist - pinchStartDistance;
            const sensitivity = 5.0;
            targetScale = pinchStartScale + (delta * sensitivity);
            targetScale = Math.max(0.1, targetScale);
        } else {
            wasPinching = false;
        }

        // --- Rotation Logic (Directional Two-Finger Swipe) ---
        for (let i = 0; i < results.multiHandLandmarks.length; i++) {
            const landmarks = results.multiHandLandmarks[i];
            const label = results.multiHandedness[i].label; // "Left" or "Right"

            // Only apply rotation if showing two-finger swipe gesture
            if (!isTwoFingerSwipe(landmarks)) {
                continue; // Skip this hand if not showing two fingers
            }

            const x = landmarks[9].x; // Middle finger MCP

            if (previousHandX[label] !== undefined) {
                const deltaX = x - previousHandX[label];

                // Right Hand: Swipe Left (deltaX < 0) -> Spin Left (Face moves Left)
                // deltaX is negative. -= negative is positive velocity (Rot Y +)
                if (label === 'Right' && deltaX < 0) {
                    rotationVelocityY -= deltaX * 0.8;
                    console.log('✌️ Right hand two-finger swipe left, velocity:', rotationVelocityY.toFixed(3));
                }

                // Left Hand: Swipe Right (deltaX > 0) -> Spin Right (Face moves Right)
                // deltaX is positive. -= positive is negative velocity (Rot Y -)
                if (label === 'Left' && deltaX > 0) {
                    rotationVelocityY -= deltaX * 0.8;
                    console.log('✌️ Left hand two-finger swipe right, velocity:', rotationVelocityY.toFixed(3));
                }
            }
            previousHandX[label] = x;
        }
    }
}

function isFist(landmarks) {
    const wrist = landmarks[0];
    // Fingers: Index(8), Middle(12), Ring(16), Pinky(20)
    // PIPs: Index(6), Middle(10), Ring(14), Pinky(18)
    // We compare distance from wrist to tip vs wrist to PIP.
    // If Tip is closer to wrist than PIP, it's curled.

    const fingers = [
        { tip: 8, pip: 6 },
        { tip: 12, pip: 10 },
        { tip: 16, pip: 14 },
        { tip: 20, pip: 18 }
    ];

    let curledCount = 0;
    for (let f of fingers) {
        const tip = landmarks[f.tip];
        const pip = landmarks[f.pip];

        const dTip = (tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2; // Squared dist is enough
        const dPip = (pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2;

        if (dTip < dPip) {
            curledCount++;
        }
    }

    // Require at least 3 fingers to be curled to consider it a fist (allows thumb/index variation)
    return curledCount >= 3;
}

function isTwoFingerSwipe(landmarks) {
    const wrist = landmarks[0];

    // Check if index (8) and middle (12) are extended
    // and ring (16) and pinky (20) are curled

    const indexTip = landmarks[8];
    const indexPip = landmarks[6];
    const middleTip = landmarks[12];
    const middlePip = landmarks[10];
    const ringTip = landmarks[16];
    const ringPip = landmarks[14];
    const pinkyTip = landmarks[20];
    const pinkyPip = landmarks[18];

    // Calculate distances from wrist
    const dIndexTip = Math.sqrt((indexTip.x - wrist.x) ** 2 + (indexTip.y - wrist.y) ** 2);
    const dIndexPip = Math.sqrt((indexPip.x - wrist.x) ** 2 + (indexPip.y - wrist.y) ** 2);
    const dMiddleTip = Math.sqrt((middleTip.x - wrist.x) ** 2 + (middleTip.y - wrist.y) ** 2);
    const dMiddlePip = Math.sqrt((middlePip.x - wrist.x) ** 2 + (middlePip.y - wrist.y) ** 2);
    const dRingTip = Math.sqrt((ringTip.x - wrist.x) ** 2 + (ringTip.y - wrist.y) ** 2);
    const dRingPip = Math.sqrt((ringPip.x - wrist.x) ** 2 + (ringPip.y - wrist.y) ** 2);
    const dPinkyTip = Math.sqrt((pinkyTip.x - wrist.x) ** 2 + (pinkyTip.y - wrist.y) ** 2);
    const dPinkyPip = Math.sqrt((pinkyPip.x - wrist.x) ** 2 + (pinkyPip.y - wrist.y) ** 2);

    // Index and middle should be extended (tip farther than PIP)
    const indexExtended = dIndexTip > dIndexPip * 1.1;
    const middleExtended = dMiddleTip > dMiddlePip * 1.1;

    // Ring and pinky should be curled (tip closer than PIP)
    const ringCurled = dRingTip < dRingPip;
    const pinkyCurled = dPinkyTip < dPinkyPip;

    return indexExtended && middleExtended && ringCurled && pinkyCurled;
}

function isOpenPalm(landmarks) {
    const wrist = landmarks[0];
    const palmBase = landmarks[9]; // Middle finger MCP (base of palm)

    // Fingers: Index(8), Middle(12), Ring(16), Pinky(20)
    // PIPs: Index(6), Middle(10), Ring(14), Pinky(18)

    const fingers = [
        { tip: 8, pip: 6, name: 'index' },
        { tip: 12, pip: 10, name: 'middle' },
        { tip: 16, pip: 14, name: 'ring' },
        { tip: 20, pip: 18, name: 'pinky' }
    ];

    let extendedCount = 0;
    const fingerDetails = [];

    for (let f of fingers) {
        const tip = landmarks[f.tip];
        const pip = landmarks[f.pip];

        const dTip = Math.sqrt((tip.x - wrist.x) ** 2 + (tip.y - wrist.y) ** 2);
        const dPip = Math.sqrt((pip.x - wrist.x) ** 2 + (pip.y - wrist.y) ** 2);

        const ratio = dTip / dPip;
        fingerDetails.push(`${f.name}:${ratio.toFixed(2)}`);

        // Finger must be MUCH farther (at least 30% more distance) - increased from 20%
        if (dTip > dPip * 1.3) {
            extendedCount++;
        }
    }

    // Check palm orientation - palm should be facing camera (z-depth check)
    const middleTip = landmarks[12];
    const palmDepthDiff = Math.abs(middleTip.z - palmBase.z);

    // Much stricter palm flatness check - reduced from 0.1 to 0.05
    const isPalmFlat = palmDepthDiff < 0.05;

    const result = extendedCount >= 4 && isPalmFlat;

    // Log details when detection happens
    if (result) {
        console.log('OpenPalm details:', fingerDetails.join(', '),
            'depth:', palmDepthDiff.toFixed(3),
            'extended:', extendedCount,
            'flat:', isPalmFlat);
    }

    return result;
}

function isPinch(landmarks) {
    const thumbTip = landmarks[4];
    const indexTip = landmarks[8];

    const d = Math.sqrt((thumbTip.x - indexTip.x) ** 2 + (thumbTip.y - indexTip.y) ** 2);

    // Threshold for pinch (normalized coordinates)
    return d < 0.05;
}

function onWindowResize() {
    camera.aspect = window.innerWidth / window.innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(window.innerWidth, window.innerHeight);
}

function animate() {
    requestAnimationFrame(animate);

    // --- Physics & Logic ---

    // If frozen, skip all physics updates
    if (!isFrozen) {
        // Smoothly interpolate current scale to target scale (Elasticity)
        const oldScale = currentScale;
        currentScale += (targetScale - currentScale) * CONFIG.elasticity;

        if (Math.abs(oldScale - currentScale) > 0.01) {
            console.log('Animate: currentScale changed from', oldScale.toFixed(3), 'to', currentScale.toFixed(3), 'target:', targetScale.toFixed(3));
        }

        // Apply Rotation Velocity (Inertia)
        cubeGroup.rotation.y += rotationVelocityY;

        // Friction / Damping
        rotationVelocityY *= 0.95;

        // Idle rotation if velocity is very low and no interaction
        if (!isHandDetected && Math.abs(rotationVelocityY) < 0.001) {
            cubeGroup.rotation.y += CONFIG.idleRotationSpeed;
        }
    }

    // Apply Scale to the entire Group (even when frozen, to maintain current state)
    cubeGroup.scale.setScalar(currentScale);

    // Idle rotation handled above with friction

    renderer.render(scene, camera);
}

// Run
init();
