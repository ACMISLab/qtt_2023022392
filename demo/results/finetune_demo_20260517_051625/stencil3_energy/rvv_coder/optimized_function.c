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

    int i = 1;
    int interior = n - 2;
    size_t vlmax = __riscv_vsetvl_e32m1((size_t)interior);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    while (i < n - 1) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - 1 - i));

        vfloat32m1_t v0 = __riscv_vle32_v_f32m1(in + i - 1, vl);
        vfloat32m1_t v1 = __riscv_vle32_v_f32m1(in + i, vl);
        vfloat32m1_t v2 = __riscv_vle32_v_f32m1(in + i + 1, vl);

        vfloat32m1_t vout = __riscv_vfmul_vf_f32m1(v0, 0.25f, vl);
        vout = __riscv_vfmacc_vf_f32m1(vout, 0.5f, v1, vl);
        vout = __riscv_vfmacc_vf_f32m1(vout, -0.125f, v2, vl);

        __riscv_vse32_v_f32m1(out + i, vout, vl);

        vfloat32m1_t vabs = __riscv_vfabs_v_f32m1(vout, vl);
        vsum = __riscv_vfadd_vv_f32m1(vsum, vabs, vl);

        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    energy += __riscv_vfmv_f_s_f32m1_f32(vred);

    return energy;
}