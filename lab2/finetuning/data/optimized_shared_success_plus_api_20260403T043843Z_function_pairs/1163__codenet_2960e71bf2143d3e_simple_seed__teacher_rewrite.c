/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1163
 * Dataset record id: teacher::codenet_2960e71bf2143d3e_simple_seed::grounded_direct_v1
 * sample_id: codenet_2960e71bf2143d3e_simple_seed
 * split: train
 * source: teacher_rewrite
 * source_origin: project_codenet_cpp1000_retry_simple_seed
 * profile_bucket: vec1d_int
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
int simple_seed_function(const int *src, int *dst, int M) {
    int count = 0;
    M++;
    for (int m = M; m <= 10; ++m) {
        int v = src[m] + ((m % 2 == 1) ? 20 : 19);
        dst[m] = v;
        count += v;
    }
    return count;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int simple_seed_function(const int *src, int *dst, int M)
{
    M++;
    if (M > 10) {
        return 0;
    }

    int n = 11 - M;
    const size_t vlmax = __riscv_vsetvl_e32m1((size_t)n);
    const vuint32m1_t vid = __riscv_vid_v_u32m1(vlmax);
    const vint32m1_t vzero = __riscv_vmv_v_x_i32m1(0, vlmax);
    const vint32m1_t v19 = __riscv_vmv_v_x_i32m1(19, vlmax);

    vint32m1_t vsum = vzero;
    for (int off = 0; off < n; off += (int)vlmax) {
        int rem = n - off;
        vbool32_t m = __riscv_vmsltu_vx_u32m1_b32(vid, (uint32_t)rem, vlmax);

        const int32_t *psrc = (const int32_t *)(src + M + off);
        vint32m1_t vsrc = __riscv_vle32_v_i32m1_m(m, psrc, vlmax);
        vsrc = __riscv_vmerge_vxm_i32m1(vsrc, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);

        vint32m1_t vido = __riscv_vreinterpret_v_u32m1_i32m1(vid);
        vint32m1_t vidx = __riscv_vadd_vx_i32m1(vido, (int32_t)(M + off), vlmax);
        vint32m1_t vpar = __riscv_vand_vx_i32m1(vidx, 1, vlmax);
        vint32m1_t vadd = __riscv_vadd_vv_i32m1(v19, vpar, vlmax);

        vint32m1_t v = __riscv_vadd_vv_i32m1(vsrc, vadd, vlmax);
        __riscv_vse32_v_i32m1_m(m, (int32_t *)(dst + M + off), v, vlmax);

        v = __riscv_vmerge_vxm_i32m1(v, 0, __riscv_vmnot_m_b32(m, vlmax), vlmax);
        vsum = __riscv_vadd_vv_i32m1(vsum, v, vlmax);
    }

    vint32m1_t vzero1 = __riscv_vmv_v_x_i32m1(0, 1);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, vzero1, vlmax);
    int32_t sum = 0;
    __riscv_vse32_v_i32m1(&sum, vred, 1);
    return (int)sum;
}
