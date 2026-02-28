#version 330 core

uniform mat4 u_mvp;
uniform mat4 u_model;

in vec3 in_pos;
in vec3 in_normal;

out vec3 v_world_pos;
out vec3 v_normal;

void main() {
    v_world_pos = (u_model * vec4(in_pos, 1.0)).xyz;
    v_normal    = normalize(mat3(u_model) * in_normal);
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
