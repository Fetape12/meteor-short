#version 330 core

uniform vec3 u_sun_dir;
uniform vec3 u_cam_pos;

in vec3 v_world_pos;
in vec3 v_normal;

out vec4 frag_color;

void main() {
    vec3 N = normalize(v_normal);
    vec3 V = normalize(u_cam_pos - v_world_pos);
    vec3 L = normalize(u_sun_dir);

    // Rayleigh-like phase: brighter toward sun
    float cosTheta = dot(normalize(v_world_pos), L);
    float rayleigh = 1.0 + cosTheta * cosTheta;

    // Silhouette rim: atmosphere thickens on edges
    float rim      = 1.0 - abs(dot(N, V));
    rim            = pow(rim, 2.2);

    // Only scatter where sunlit
    float sun_fac  = smoothstep(-0.35, 0.45, dot(N, L));

    // Base sky colour
    vec3 sky = vec3(0.12, 0.36, 1.0) * rayleigh * sun_fac;

    // Warm sunset tint near the terminator
    float terminator = clamp(1.0 - abs(dot(N, L) * 3.2), 0.0, 1.0);
    sky = mix(sky, vec3(1.0, 0.38, 0.08), terminator * 0.65);

    float alpha = clamp(rim * (sun_fac * 0.72 + 0.08), 0.0, 0.62);

    frag_color = vec4(sky * rim, alpha);
}
