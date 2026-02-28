#version 330 core

uniform sampler2D u_day_tex;
uniform sampler2D u_night_tex;
uniform sampler2D u_clouds_tex;
uniform sampler2D u_specular_tex;

uniform vec3  u_sun_dir;
uniform vec3  u_cam_pos;
uniform float u_cloud_offset;

// Crater decal (procedural)
uniform float u_crater_u;
uniform float u_crater_v;
uniform float u_crater_radius;
uniform float u_crater_alpha;

in vec3 v_world_pos;
in vec3 v_normal;
in vec2 v_uv;

out vec4 frag_color;

void main() {
    vec3 N = normalize(v_normal);
    vec3 L = normalize(u_sun_dir);
    vec3 V = normalize(u_cam_pos - v_world_pos);

    float NdotL = dot(N, L);

    // Soft day/night terminator with atmospheric bleed
    float day_factor   = smoothstep(-0.15, 0.12, NdotL);
    float night_factor = 1.0 - smoothstep(-0.08, 0.18, NdotL);

    // Textures
    vec3 day_col   = texture(u_day_tex, v_uv).rgb;
    vec3 night_col = texture(u_night_tex, v_uv).rgb;

    // Cloud layer with independent scroll
    vec2 cloud_uv  = vec2(fract(v_uv.x + u_cloud_offset), v_uv.y);
    float cloud_a  = texture(u_clouds_tex, cloud_uv).r;

    // Ocean specular gloss
    float gloss    = texture(u_specular_tex, v_uv).r;
    vec3  H        = normalize(L + V);
    float spec_pow = pow(max(dot(N, H), 0.0), 80.0);
    vec3  spec_col = vec3(1.4, 1.2, 1.0) * spec_pow * gloss * max(NdotL, 0.0) * 2.5;

    // Blend clouds over land on the day side
    vec3 surface = mix(day_col, vec3(1.0), cloud_a * 0.9);
    surface = surface * max(NdotL * 0.95 + 0.05, 0.0) * day_factor;

    // Night lights on the dark side
    surface += night_col * night_factor * 0.9;

    // Ocean specular
    surface += spec_col * day_factor;

    // Crater decal: burnt dark splat + bright ejecta ring
    if (u_crater_radius > 0.0) {
        vec2  d      = v_uv - vec2(u_crater_u, u_crater_v);
        float r      = length(d) / u_crater_radius;
        float inner  = u_crater_alpha * smoothstep(1.0, 0.15, r);
        float ejecta = u_crater_alpha * smoothstep(1.6, 1.0, r) * smoothstep(0.75, 1.0, r) * 0.35;

        vec3 burnt  = mix(surface, vec3(0.04, 0.025, 0.015), inner * 0.88);
        surface     = burnt + vec3(0.35, 0.28, 0.18) * ejecta;
    }

    // Atmospheric rim glow (forward-scatter approximation)
    float rim       = pow(1.0 - max(dot(N, V), 0.0), 3.2);
    float atm_sun   = max(dot(normalize(L + V * 0.4), N), 0.0);
    vec3  atm_col   = mix(vec3(0.08, 0.28, 0.92), vec3(0.65, 0.82, 1.0), atm_sun);
    float atm_light = max(NdotL + 0.35, 0.0);
    surface += atm_col * rim * 0.55 * atm_light;

    frag_color = vec4(surface, 1.0);
}
