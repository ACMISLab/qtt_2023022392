/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6091
 * Dataset record id: teacher::codenet_62551e71641ac701_simple_seed::whitelist_strict_v1
 * sample_id: codenet_62551e71641ac701_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_fp
 *
 * The scalar implementation is kept in a disabled block so this file
 * can still be opened or compiled with only the active RVV function visible.
 */

#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <riscv_vector.h>

/* ===== Scalar function from the prompt ===== */
#if 0
void codenet_simple_seed_fp_v1_retry_v1(const unsigned char *in, float *out, int n, float mul, float add){
    int i=0;
    while(i<n){
        unsigned char c=in[i];
        unsigned int d=(unsigned int)(c-(unsigned char)'0');
        unsigned int isdig=(d<=9u);
        float x=isdig?(float)d:0.0f;
        out[i]=x*mul+add;
        i++;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void codenet_simple_seed_fp_v1_retry_v1(const unsigned char *in, float *out, int n, float mul, float add)
{
    if (n <= 0) {
        return;
    }

    int i = 0;
    const uint8_t *in_u8 = (const uint8_t *)in;
    while (i < n) {
        size_t vl = __riscv_vsetvl_e8m1((size_t)(n - i));

        vuint8m1_t vc = __riscv_vle8_v_u8m1(in_u8 + (size_t)i, vl);
        vuint8m1_t vd = __riscv_vsub_vx_u8m1(vc, (uint8_t)'0', vl);
        vbool8_t mdig = __riscv_vmsleu_vx_u8m1_b8(vd, 9u, vl);

        vuint32m4_t vd_u32 = __riscv_vzext_vf4_u32m4(vd, vl);
        vfloat32m4_t vx = __riscv_vfcvt_f_xu_v_f32m4(vd_u32, vl);
        vfloat32m4_t vzero = __riscv_vfmv_v_f_f32m4(0.0f, vl);
        vfloat32m4_t vxdig = __riscv_vmerge_vvm_f32m4(vzero, vx, mdig, vl);

        vfloat32m4_t vm = __riscv_vfmul_vf_f32m4(vxdig, mul, vl);
        vfloat32m4_t vout = __riscv_vfadd_vf_f32m4(vm, add, vl);
        __riscv_vse32_v_f32m4(out + (size_t)i, vout, vl);

        i += (int)vl;
    }
}
