#version 330 core

uniform sampler2D u_scene;
uniform float     u_threshold;

in vec2 v_uv;

out vec4 frag_color;

float luminance(vec3 c) {
    return dot(c, vec3(0.2126, 0.7152, 0.0722));
}

void main() {
    vec3  col = texture(u_scene, v_uv).rgb;
    float lum = luminance(col);

    // Soft knee: avoids hard clipping
    float excess = max(lum - u_threshold, 0.0);
    float bright = excess / max(lum, 0.0001);

    frag_color = vec4(col * bright, 1.0);
}
