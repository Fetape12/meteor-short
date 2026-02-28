#version 330 core

uniform sampler2D u_scene;
uniform sampler2D u_bloom;
uniform float     u_bloom_strength;
uniform float     u_exposure;
uniform float     u_vignette_strength;
uniform float     u_grain_strength;
uniform float     u_time;

in vec2 v_uv;

out vec4 frag_color;

// ACES filmic tone mapping (Hill approximation)
vec3 aces_tonemap(vec3 x) {
    const float a = 2.51, b = 0.03, c = 2.43, d = 0.59, e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
}

// Pseudo-random noise for film grain
float rand(vec2 co) {
    return fract(sin(dot(co, vec2(12.9898, 78.233))) * 43758.5453);
}

void main() {
    vec3 scene = texture(u_scene, v_uv).rgb;
    vec3 bloom = texture(u_bloom, v_uv).rgb;

    // Combine scene + bloom, apply exposure
    vec3 hdr = (scene + bloom * u_bloom_strength) * u_exposure;

    // ACES tone mapping (linear HDR → display LDR)
    vec3 ldr = aces_tonemap(hdr);

    // Radial vignette
    vec2  uv_c = v_uv - 0.5;
    float vig  = 1.0 - dot(uv_c, uv_c) * u_vignette_strength * 3.8;
    ldr *= clamp(vig, 0.0, 1.0);

    // Film grain (frame-varying)
    float grain = rand(v_uv + fract(u_time * 0.17283)) * 2.0 - 1.0;
    ldr += grain * u_grain_strength;

    // Gamma: linear → sRGB
    ldr = pow(clamp(ldr, 0.0, 1.0), vec3(1.0 / 2.2));

    frag_color = vec4(ldr, 1.0);
}
