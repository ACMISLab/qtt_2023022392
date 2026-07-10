/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 2896
 * Dataset record id: teacher::codenet_6aa4f27b66bee6b8_simple_seed::grounded_direct_v1
 * sample_id: codenet_6aa4f27b66bee6b8_simple_seed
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
int solve(const int *x, const int *y, const int *z, int n) {
    int minimum = 2147483647;
    int found = 0;
    for (int i = 0; i < n; ++i) {
        int xi = x[i];
        int sum = xi + y[i] + z[i];
        if (xi >= 0 && (!found || sum < minimum)) {
            minimum = sum;
            found = 1;
        }
    }
    return found ? minimum : -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int solve(const int *x, const int *y, const int *z, int n)
{
    if (n <= 0) {
        return -1;
    }

    const uint32_t *px = (const uint32_t *)x;
    const uint32_t *py = (const uint32_t *)y;
    const uint32_t *pz = (const uint32_t *)z;

    size_t vlmax = __riscv_vsetvl_e64m2((size_t)n);
    vuint64m2_t vmin_pack = __riscv_vmv_v_x_u64m2(~(uint64_t)0, vlmax);

    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vuint32m1_t vx = __riscv_vle32_v_u32m1(px + i, vl);
        vuint32m1_t vy = __riscv_vle32_v_u32m1(py + i, vl);
        vuint32m1_t vz = __riscv_vle32_v_u32m1(pz + i, vl);

        vuint32m1_t sign = __riscv_vand_vx_u32m1(vx, (uint32_t)0x80000000u, vl);
        vbool32_t minvalid = __riscv_vmseq_vx_u32m1_b32(sign, (uint32_t)0, vl);

        vuint32m1_t vxy = __riscv_vadd_vv_u32m1(vx, vy, vl);
        vuint32m1_t vsum = __riscv_vadd_vv_u32m1(vxy, vz, vl);
        vuint32m1_t key = __riscv_vxor_vx_u32m1(vsum, (uint32_t)0x80000000u, vl);

        vuint32m1_t vzero32 = __riscv_vmv_v_x_u32m1((uint32_t)0, vl);
        vuint64m2_t key64 = __riscv_vwaddu_vv_u64m2(key, vzero32, vl);

        vbool32_t minvalid_not = __riscv_vmnot_m_b32(minvalid, vl);
        vuint32m1_t invalid_flag = __riscv_vmv_v_x_u32m1((uint32_t)0, vl);
        invalid_flag = __riscv_vmerge_vxm_u32m1(invalid_flag, (uint32_t)1, minvalid_not, vl);
        vuint64m2_t inv64 = __riscv_vwaddu_vv_u64m2(invalid_flag, vzero32, vl);
        inv64 = __riscv_vsll_vx_u64m2(inv64, (uint64_t)32, vl);

        vuint64m2_t pack = __riscv_vadd_vv_u64m2(key64, inv64, vl);
        vmin_pack = __riscv_vminu_vv_u64m2(vmin_pack, pack, vl);

        i += (int)vl;
    }

    size_t vl1_64 = __riscv_vsetvl_e64m1((size_t)1);
    vuint64m1_t vinit = __riscv_vmv_v_x_u64m1(~(uint64_t)0, vl1_64);
    vuint64m1_t vred = __riscv_vredminu_vs_u64m2_u64m1(vmin_pack, vinit, vlmax);
    uint64_t best;
    __riscv_vse64_v_u64m1(&best, vred, vl1_64);

    if (best >= (1ULL << 32)) {
        return -1;
    }
    uint32_t key = (uint32_t)best;
    int32_t sum = (int32_t)(key ^ 0x80000000u);
    return (int)sum;
}
