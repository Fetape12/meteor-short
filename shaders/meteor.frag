#version 330 core

uniform vec3  u_sun_dir;
uniform vec3  u_cam_pos;
uniform float u_glow_intensity;   // 0 = cold rock, 8+ = white-hot plasma
uniform vec3  u_velocity_dir;     // normalised flight direction (ablation front)

in vec3 v_world_pos;
in vec3 v_normal;

out vec4 frag_color;

void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_sun_dir);
    vec3 V = normalize(u_cam_pos - v_world_pos);

    float NdotL = max(dot(N, L), 0.0);

    // Rocky base colour
    vec3 rock = vec3(0.20, 0.15, 0.12);
    vec3 diffuse = rock * (NdotL * 0.7 + 0.06);

    // Heat: front face (into velocity) ablates the most
    float ablation = max(dot(-N, normalize(u_velocity_dir)), 0.0);
    ablation = pow(ablation, 0.7);

    // Temperature ramp: dark → orange → yellow-white
    vec3 cold_col = vec3(1.0, 0.28, 0.04);
    vec3 hot_col  = vec3(2.2, 1.8, 1.0);
    float t_heat  = clamp(u_glow_intensity / 7.0, 0.0, 1.0);
    vec3 heat_col = mix(cold_col, hot_col, t_heat);

    float glow    = ablation * u_glow_intensity;

    // Thin emissive coat over the whole surface at high intensity
    float global_glow = u_glow_intensity * 0.18;

    vec3 color = diffuse + heat_col * glow + heat_col * global_glow;

    frag_color = vec4(color, 1.0);
}
