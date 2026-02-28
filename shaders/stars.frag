#version 330 core

uniform float u_time;

in vec2 v_uv;

out vec4 frag_color;

float hash(vec2 p) {
    return fract(sin(dot(p, vec2(127.1, 311.7))) * 43758.5453);
}

void main() {
    // Each "cell" can contain one star
    vec2 uv   = v_uv * vec2(220.0, 110.0);
    vec2 cell = floor(uv);
    vec2 fr   = fract(uv);

    float star_val = 0.0;

    for (int x = -1; x <= 1; ++x) {
        for (int y = -1; y <= 1; ++y) {
            vec2 nb       = cell + vec2(x, y);
            vec2 star_pos = vec2(hash(nb + 0.0), hash(nb + 99.3));
            vec2 diff     = fr - (vec2(x, y) + star_pos);
            float r       = length(diff);

            float brightness = hash(nb + 17.5);
            float size       = 0.018 + brightness * 0.045;
            star_val        += brightness * smoothstep(size, 0.0, r);
        }
    }

    // Subtle twinkle per star
    float twinkle = 0.82 + 0.18 * sin(u_time * 2.8 + hash(cell) * 94.0);
    float val = star_val * twinkle;

    // Colour tint: slight blue/white/warm variation
    float tint = hash(cell + 55.1);
    vec3 col = mix(vec3(0.85, 0.90, 1.0), vec3(1.0, 0.92, 0.80), tint);

    frag_color = vec4(col * val, clamp(val, 0.0, 1.0));
}
