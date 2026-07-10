/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 4669
 * Dataset record id: teacher::codenet_b4cdd30faba89e04_simple_seed::grounded_direct_v1
 * sample_id: codenet_b4cdd30faba89e04_simple_seed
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
int distance(int *visited, int size, int start, int goal) {
    int dir;
    int steps = 0;
    if (start < 0 || goal < 0 || start >= size || goal >= size) {
        return -1;
    }
    dir = (start <= goal) ? 1 : -1;
    for (int cur = start; cur != goal; cur += dir) {
        *(visited + cur) = 1;
        steps++;
    }
    *(visited + goal) = 1;
    return steps;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int distance(int *visited, int size, int start, int goal)
{
    if (start < 0 || goal < 0 || start >= size || goal >= size) {
        return -1;
    }

    int lo = start;
    int hi = goal;
    if (lo > hi) {
        lo = goal;
        hi = start;
    }

    int steps = hi - lo;
    int remaining = steps + 1;
    int32_t *dst = (int32_t *)(visited + lo);

    for (int done = 0; done < remaining;) {
        size_t vl = __riscv_vsetvl_e32m8((size_t)(remaining - done));
        vint32m8_t v1 = __riscv_vmv_v_x_i32m8((int32_t)1, vl);
        __riscv_vse32_v_i32m8(dst + done, v1, vl);
        done += (int)vl;
    }

    return steps;
}
