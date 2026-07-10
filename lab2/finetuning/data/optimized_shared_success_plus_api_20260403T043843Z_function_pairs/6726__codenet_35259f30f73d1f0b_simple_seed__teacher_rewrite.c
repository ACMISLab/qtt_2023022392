/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 6726
 * Dataset record id: teacher::codenet_35259f30f73d1f0b_simple_seed::grounded_direct_v1
 * sample_id: codenet_35259f30f73d1f0b_simple_seed
 * split: val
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
int sieve(int n, int *is_prime){
    int p = 0;
    for (int i = 0; i <= n; ++i) {
        int v = (i > 1);
        is_prime[i] = v;
        p += v;
    }
    return p;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int sieve(int n, int *is_prime)
{
    int p = 0;
    if (n < 0) {
        return 0;
    }

    int limit = n + 1;
    int32_t *dst = (int32_t *)is_prime;

    size_t vl_red = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t vsum = __riscv_vmv_v_x_i32m1(0, vl_red);

    for (int i = 0; i < limit; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(limit - i));
        vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
        vuint32m1_t vindex = __riscv_vadd_vx_u32m1(vid, (uint32_t)i, vl);
        vbool32_t mgt1 = __riscv_vmsgtu_vx_u32m1_b32(vindex, 1u, vl);

        vint32m1_t v0 = __riscv_vmv_v_x_i32m1(0, vl);
        vint32m1_t v1 = __riscv_vmv_v_x_i32m1(1, vl);
        vint32m1_t vv = __riscv_vmerge_vvm_i32m1(v0, v1, mgt1, vl);

        __riscv_vse32_v_i32m1(dst + i, vv, vl);
        vsum = __riscv_vadd_vv_i32m1(vsum, vv, vl);
        i += (int)vl;
    }

    __riscv_vsetvl_e32m1((size_t)limit);
    vl_red = __riscv_vsetvl_e32m1((size_t)limit);
    vint32m1_t z = __riscv_vmv_v_x_i32m1(0, vl_red);
    vint32m1_t vred = __riscv_vredsum_vs_i32m1_i32m1(vsum, z, vl_red);
    p = __riscv_vmv_x_s_i32m1_i32(vred);
    return p;
}
