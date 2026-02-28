#version 330 core

uniform mat4 u_mvp;

// Per-vertex: world position of this billboard corner,
// UV along/across the trail, age (0=tip, 1=tail)
in vec3  in_pos;
in vec2  in_uv;
in float in_age;

out vec2  v_uv;
out float v_age;

void main() {
    v_uv        = in_uv;
    v_age       = in_age;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
