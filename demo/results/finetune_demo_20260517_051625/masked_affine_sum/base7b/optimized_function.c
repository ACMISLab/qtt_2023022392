float target_masked_affine_sum(int n, const float *x, const float *scale, const float *bias, float threshold, float *out)
{
    vfloat32m1_t vx, vscale, vbias, vy, vz, vthreshold, vsum;
    vbool32_t vmask;
    size_t vl;

    vsum = vfmv_s_f_f32m1(0.0f, vsetvl_e32m1(n));
    for (int i = 0; i < n; i += vl) {
        vl = vsetvl_e32m1(n - i);
        vx = vle32_v_f32m1(x + i, vl);
        vscale = vle32_v_f32m1(scale + i, vl);
        vbias = vle32_v_f32m1(bias + i, vl);

        vy = vfma_vv_f32m1(vx, vscale, vbias, vl);
        vz = vfma_vv_f32m1(vy, vy, 0.25f, vl);
        vz = vfsub_vv_f32m1(vz, 0.125f, vl);

        vthreshold = vfmv_s_f_f32m1(threshold, vl);
        vmask = vcmpgt_vv_v_b32m1(vz, vthreshold, vl);
        vsum = vfadd_vv_f32m1(vsum, vz, vmask, vl);
        vse32_v_f32m1(out + i, vz, vmask, vl);
    }
    return vfirst_m_f32m1(vsum, vsetvl_e32m1(1));
}