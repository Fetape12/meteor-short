#version 330 core

uniform mat4 u_mvp;
uniform mat4 u_model;
uniform mat4 u_normal_mat;

in vec3 in_pos;
in vec3 in_normal;
in vec2 in_uv;

out vec3 v_world_pos;
out vec3 v_normal;
out vec2 v_uv;

void main() {
    vec4 world = u_model * vec4(in_pos, 1.0);
    v_world_pos = world.xyz;
    v_normal    = normalize(mat3(u_normal_mat) * in_normal);
    v_uv        = in_uv;
    gl_Position = u_mvp * vec4(in_pos, 1.0);
}
