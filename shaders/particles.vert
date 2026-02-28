#version 330 core

uniform mat4 u_view;
uniform mat4 u_proj;
uniform vec3 u_cam_right;
uniform vec3 u_cam_up;

// Per-vertex (billboard quad corner)
in vec3 in_quad_pos;      // local offset in camera-aligned space

// Per-instance
in vec3  in_instance_pos;
in float in_instance_size;
in vec4  in_instance_color;
in float in_instance_age;   // normalised 0=new .. 1=dead

out vec2  v_uv;
out vec4  v_color;
out float v_age;

void main() {
    // Expand billboard in camera space
    vec3 world = in_instance_pos
                 + u_cam_right * in_quad_pos.x * in_instance_size
                 + u_cam_up    * in_quad_pos.y * in_instance_size;

    v_uv   = in_quad_pos.xy + 0.5;
    v_color = in_instance_color;
    v_age   = in_instance_age;

    gl_Position = u_proj * u_view * vec4(world, 1.0);
}
