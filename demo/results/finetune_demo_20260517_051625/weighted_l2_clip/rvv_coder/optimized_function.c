float target_weighted_l2_clip(int n, const float *a, const float *b, const float *w, float lower, float upper)
{
    if (n <= 0) {
        return 0.0f;
    }

    size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    vfloat32m1_t vacc = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);

    int i = 0;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vfloat32m1_t va = __riscv_vle32_v_f32m1(a + i, vl);
        vfloat32m1_t vb = __riscv_vle32_v_f32m1(b + i, vl);
        vfloat32m1_t vw = __riscv_vle32_v_f32m1(w + i, vl);

        vfloat32m1_t vdiff = __riscv_vfsub_vv_f32m1(va, vb, vl);
        vfloat32m1_t vsq = __riscv_vfmul_vv_f32m1(vdiff, vdiff, vl);
        vfloat32m1_t vterm = __riscv_vfmul_vv_f32m1(vsq, vw, vl);

        vbool32_t m_lt = __riscv_vmflt_vf_f32m1_b32(vterm, lower, vl);
        vbool32_t m_gt = __riscv_vmfgt_vf_f32m1_b32(vterm, upper, vl);
        vterm = __riscv_vfmerge_vfm_f32m1(vterm, lower, m_lt, vl);
        vterm = __riscv_vfmerge_vfm_f32m1(vterm, upper, m_gt, vl);

        vacc = __riscv_vfadd_vv_f32m1(vacc, vterm, vl);
        i += (int)vl;
    }

    vfloat32m1_t vzero = __riscv_vfmv_v_f_f32m1(0.0f, vlmax);
    vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m1_f32m1(vacc, vzero, vlmax);
    return __riscv_vfmv_f_s_f32m1_f32(vsum);
}