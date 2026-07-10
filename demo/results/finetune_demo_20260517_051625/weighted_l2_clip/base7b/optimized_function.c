float target_weighted_l2_clip(int n, const float *a, const float *b, const float *w, float lower, float upper)
{
    float acc = 0.0f;
    size_t vlmax = __riscv_vsetvl_e32m128(n);
    for (size_t i = 0; i < n; i += vlmax) {
        vfloat32m128 va = __riscv_vle32_v_f32m128(a + i, vlmax);
        vfloat32m128 vb = __riscv_vle32_v_f32m128(b + i, vlmax);
        vfloat32m128 vw = __riscv_vle32_v_f32m128(w + i, vlmax);
        vfloat32m128 vdiff = __riscv_vsub_vv_f32m128(va, vb, vlmax);
        vfloat32m128 vterm = __riscv_vmul_vv_f32m128(vdiff, vdiff, vlmax);
        vterm = __riscv_vmul_vv_f32m128(vterm, vw, vlmax);
        vterm = __riscv_vclip2_vf_f32m128(vterm, lower, upper, vlmax);
        acc += __riscv_vsredsum_vs_f32m128_f32m128(acc, vterm, vlmax);
    }
    return acc;
}