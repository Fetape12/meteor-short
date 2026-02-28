#version 330 core

uniform float u_glow_intensity;

in vec2  v_uv;
in float v_age;

out vec4 frag_color;

void main() {
    // Cross-section: bright core, fades to edge
    float cx      = abs(v_uv.x - 0.5) * 2.0;  // 0 at centre, 1 at edge
    float core    = pow(1.0 - cx, 2.0);

    // Along-trail fade: tip is brightest (age=0), tail fades out
    float fade    = pow(1.0 - v_age, 1.4);

    // Colour: white-orange core → deep orange outer
    vec3 core_col  = vec3(2.4, 2.0, 1.3);
    vec3 outer_col = vec3(1.2, 0.32, 0.04);
    vec3 col       = mix(outer_col, core_col, core);

    float intensity = clamp(u_glow_intensity * 0.22, 0.0, 1.0);
    float alpha     = fade * core * intensity;

    frag_color = vec4(col * (0.6 + u_glow_intensity * 0.1), alpha);
}
