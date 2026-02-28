#version 330 core

uniform float u_radius;     // expanding ring radius 0..1
uniform float u_thickness;  // ring line thickness (UV space)
uniform float u_alpha;      // overall fade-out over time

in vec2 v_uv;

out vec4 frag_color;

void main() {
    // Distance from quad centre in [0,1] range
    vec2  d = v_uv - vec2(0.5);
    float r = length(d) * 2.0;

    // Ring: bright where r ≈ u_radius
    float dist_to_ring = abs(r - u_radius) / max(u_thickness, 0.001);
    float ring = clamp(1.0 - dist_to_ring, 0.0, 1.0);
    ring = pow(ring, 1.8);

    // Inner fill: faint glow inside the ring
    float inner_fill = smoothstep(u_radius, 0.0, r) * 0.12;

    float intensity = (ring + inner_fill) * u_alpha;

    // Colour: warm dust/fire tone
    vec3 col = mix(vec3(0.55, 0.42, 0.22), vec3(1.4, 1.1, 0.65), ring);

    frag_color = vec4(col * intensity, intensity * 0.75);
}
