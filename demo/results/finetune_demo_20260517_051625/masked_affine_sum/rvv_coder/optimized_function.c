float target_masked_affine_sum(int n, const float *x, const float *scale, const float *bias, float threshold, float *out)
{
    if (n <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vsum = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t vx = __riscv_vle32_v_f32m1(x + i, vl);
        vfloat32m1_t vs = __riscv_vle32_v_f32m1(scale + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(bias + i, vl);

        vfloat32m1_t vy = __riscv_vfmul_vv_f32m1(vx, vs, vl);
        vy = __riscv_vfadd_vv_f32m1(vy, vb, vl);

        vfloat32m1_t vyy = __riscv_vfmul_vv_f32m1(vy, vy, vl);
        vfloat32m1_t vq = __riscv_vfmul_vf_f32m1(vy, 0.25f, vl);
        vfloat32m1_t vz = __riscv_vfadd_vv_f32m1(vyy, vq, vl);
        vz = __riscv_vfadd_vf_f32m1(vz, -0.125f, vl);

        vbool32_t m = __riscv_vmfgt_vf_f32m1_b32(vz, threshold, vl);
        vfloat32m1_t vout = __riscv_vfmv_v_f_f32m1(0.0f, vl);
        vout = __riscv_vmerge_vvm_f32m1(vout, vz, m, vl);
        __riscv_vse32_v_f32m1(out + i, vout, vl);

        vsum = __riscv_vfadd_vv_f32m1(vsum, vout, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vred = __riscv_vfredusum_vs_f32m1_f32m1(vsum, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vred);
}