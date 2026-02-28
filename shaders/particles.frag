#version 330 core

in vec2  v_uv;
in vec4  v_color;
in float v_age;

out vec4 frag_color;

void main() {
    // Soft circular sprite
    vec2  d = v_uv - 0.5;
    float r = length(d) * 2.0;
    float circle = smoothstep(1.0, 0.3, r);

    float life_fade = 1.0 - v_age;
    float alpha = circle * life_fade * v_color.a;

    // Slightly hotter (brighter) when young
    vec3 col = v_color.rgb * (1.0 + (1.0 - v_age) * 0.6);

    frag_color = vec4(col, alpha);
}
