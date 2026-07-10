/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 1139
 * Dataset record id: teacher::codenet_288a886aed810083_simple_seed::grounded_direct_v1
 * sample_id: codenet_288a886aed810083_simple_seed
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
void build_prime_prefix_count(const int *IsPrime, int *PrimeCount, int n)
{
    int count = 0;
    for (int i = 0; i < n; ++i) {
        count += (IsPrime[i] != 0);
        PrimeCount[i] = count;
    }
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
void build_prime_prefix_count(const int *IsPrime, int *PrimeCount, int n)
{
    int count = 0;
    for (int i = 0; i < n; ) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));

        vint32m1_t v = __riscv_vle32_v_i32m1((const int32_t *)(IsPrime + i), vl);
        vbool32_t m = __riscv_vmsne_vx_i32m1_b32(v, 0, vl);

        vuint32m1_t vprefix = __riscv_viota_m_u32m1(m, vl);
        vprefix = __riscv_vadd_vx_u32m1_m(m, vprefix, 1u, vl);

        vuint32m1_t vbase = __riscv_vmv_v_x_u32m1((uint32_t)count, vl);
        vprefix = __riscv_vadd_vv_u32m1(vprefix, vbase, vl);

        __riscv_vse32_v_u32m1((uint32_t *)(PrimeCount + i), vprefix, vl);

        count += (int)__riscv_vcpop_m_b32(m, vl);
        i += (int)vl;
    }
}
