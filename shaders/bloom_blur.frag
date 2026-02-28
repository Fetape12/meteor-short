#version 330 core

uniform sampler2D u_tex;
uniform vec2      u_direction;   // (1,0) horizontal  or  (0,1) vertical
uniform vec2      u_tex_size;    // texture resolution in pixels

in vec2 v_uv;

out vec4 frag_color;

// 9-tap separable Gaussian weights (sigma ≈ 2.0)
const float W[5] = float[](0.227027, 0.194595, 0.121622, 0.054054, 0.016216);

void main() {
    vec2 offset = u_direction / u_tex_size;
    vec3 result = texture(u_tex, v_uv).rgb * W[0];
    for (int i = 1; i < 5; ++i) {
        result += texture(u_tex, v_uv + offset * float(i)).rgb * W[i];
        result += texture(u_tex, v_uv - offset * float(i)).rgb * W[i];
    }
    frag_color = vec4(result, 1.0);
}
