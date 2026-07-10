float target_stencil3_energy(int n, const float *in, float *out)
{
    if (n <= 0) {
        return 0.0f;
    }
    if (n == 1) {
        out[0] = in[0];
        return fabsf(out[0]);
    }

    out[0] = in[0];
    out[n - 1] = in[n - 1];
    float energy = fabsf(out[0]) + fabsf(out[n - 1]);

    size_t vlmax = __riscv_vsetvl_e32m128(n - 2);
    vfloat32m128_t vin0 = __riscv_vle32_v_f32m128(in + 1, vlmax);
    vfloat32m128_t vin1 = __riscv_vle32_v_f32m128(in + 2, vlmax);
    vfloat32m128_t vout = __riscv_vmacc_vv_f32m128(vin0, vin1, __riscv_vsll_vx_f32m128(vin0, 2), vlmax);
    vout = __riscv_vsub_vv_f32m128(vout, __riscv_vsrl_vx_f32m128(vin1, 2), vlmax);
    vout = __riscv_vfmul_vf_f32m128(vout, 0.25f, vlmax);
    vout = __riscv_vadd_vv_f32m128(vout, __riscv_vsll_vx_f32m128(vin0, 1), vlmax);
    vout = __riscv_vfmul_vf_f32m128(vout, 0.5f, vlmax);

    for (size_t i = vlmax; i < n - 2; i++) {
        float y = 0.25f * in[i - 1] + 0.5f * in[i] - 0.125f * in[i + 1];
        out[i] = y;
        energy += fabsf(y);
    }

    return energy;
}