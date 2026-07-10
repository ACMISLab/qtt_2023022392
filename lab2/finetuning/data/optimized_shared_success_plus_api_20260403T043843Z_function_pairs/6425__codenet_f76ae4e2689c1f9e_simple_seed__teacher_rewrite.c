/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6425
 * Dataset record id: teacher::codenet_f76ae4e2689c1f9e_simple_seed::skeleton_first_v1
 * sample_id: codenet_f76ae4e2689c1f9e_simple_seed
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
double simple_seed(double *c, const double *px, const double *py, const unsigned char *visit, int n, int x){
    double sum = c[0];
    double pxx = px[x];
    double pyy = py[x];
    int unvisited = 0;
    for(int i=0;i<n;i++){
        double v = sum;
        if(!visit[i]){
            double dx = px[i] - pxx;
            double dy = py[i] - pyy;
            v = sum + dx*dx + dy*dy;
            unvisited += 1;
        }
        c[i] = v;
    }
    return (unvisited==1)?sum:0.0;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
double simple_seed(double *c, const double *px, const double *py, const unsigned char *visit, int n, int x)
{
    double sum = c[0];
    double pxx = px[x];
    double pyy = py[x];
    size_t vlmax = __riscv_vsetvlmax_e64m8();
    vuint32m4_t vcntacc = __riscv_vmv_v_x_u32m4(0, vlmax);

    int i = 0;
    for (; i < n; ) {
        size_t vl = __riscv_vsetvl_e64m8((size_t)(n - i));

        vfloat64m8_t vpxv = __riscv_vle64_v_f64m8(px + i, vl);
        vfloat64m8_t vpyv = __riscv_vle64_v_f64m8(py + i, vl);

        vfloat64m8_t vdx = __riscv_vfsub_vf_f64m8(vpxv, pxx, vl);
        vfloat64m8_t vdy = __riscv_vfsub_vf_f64m8(vpyv, pyy, vl);

        vfloat64m8_t vdx2 = __riscv_vfmul_vv_f64m8(vdx, vdx, vl);
        vfloat64m8_t vdy2 = __riscv_vfmul_vv_f64m8(vdy, vdy, vl);
        vfloat64m8_t vdist2 = __riscv_vfadd_vv_f64m8(vdx2, vdy2, vl);

        vfloat64m8_t vsum = __riscv_vfmv_v_f_f64m8(sum, vl);
        vfloat64m8_t vout = __riscv_vfadd_vv_f64m8(vdist2, vsum, vl);

        vuint8m1_t vvis = __riscv_vle8_v_u8m1((const uint8_t *)(const void *)(visit + i), vl);
        vbool8_t munvis = __riscv_vmseq_vx_u8m1_b8(vvis, 0, vl);

        vfloat64m8_t vfinal = __riscv_vmerge_vvm_f64m8(vsum, vout, munvis, vl);
        __riscv_vse64_v_f64m8(c + i, vfinal, vl);

        vuint32m4_t vzero = __riscv_vmv_v_x_u32m4(0, vl);
        vuint32m4_t vadd = __riscv_vmerge_vxm_u32m4(vzero, 1u, munvis, vl);
        vcntacc = __riscv_vadd_vv_u32m4(vcntacc, vadd, vl);

        i += (int)vl;
    }

    vuint32m1_t vzero = __riscv_vmv_v_x_u32m1(0, vlmax);
    vuint32m1_t vred = __riscv_vredsum_vs_u32m4_u32m1(vcntacc, vzero, vlmax);
    unsigned int unvisited = __riscv_vmv_x_s_u32m1_u32(vred);

    return (unvisited == 1u) ? sum : 0.0;
}
