/*
 * Lab2 finetuning scalar/RVV function pair.
 * Sequence: 5273
 * Dataset record id: teacher::codenet_d19a7ea6a4d58bf8_variant_a::grounded_direct_v1
 * sample_id: codenet_d19a7ea6a4d58bf8_variant_a
 * split: train
 * source: teacher_rewrite
 * source_origin: c_corpus_thealgorithms_fission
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
int explore_stride_frontier(const int *step, const int *weight, int n, int src, int dest, int max_jump, int *level, int *queue, long long *score_out)
{
    int i = 0;
    int head = 0;
    int tail = 0;
    long long score = 0;

    if (step == 0 || weight == 0 || level == 0 || queue == 0 || score_out == 0 || n <= 0) {
        return -1;
    }
    if (src < 0 || src >= n || dest < 0 || dest >= n) {
        return -1;
    }
    if (max_jump < 0) {
        max_jump = 0;
    }

    while (i < n) {
        level[i] = -1;
        ++i;
    }

    queue[tail++] = src;
    level[src] = 0;

    while (head < tail) {
        int v = queue[head++];
        int jump = step[v];
        int neighbors[3];
        int k = 0;

        if (jump < 0) {
            jump = -jump;
        }
        if (jump > max_jump) {
            jump = max_jump;
        }

        neighbors[0] = v - jump;
        neighbors[1] = v + jump;
        neighbors[2] = v + 1;

        while (k < 3) {
            int w = neighbors[k];
            if (w >= 0 && w < n) {
                int diff = *(weight + w) - *(weight + v);
                if (diff < 0) {
                    diff = -diff;
                }

                if (level[w] == -1 && diff <= max_jump + k) {
                    level[w] = level[v] + 1;
                    queue[tail++] = w;
                    score += (long long)(*(weight + w)) * (long long)(level[w] + 1);

                    if (w == dest) {
                        int stride = (src % 3) + 1;
                        int p = 0;
                        while (p < n) {
                            if (level[p] >= 0) {
                                score += level[p];
                            }
                            p += stride;
                        }
                        *score_out = score;
                        return level[w];
                    }
                } else if (level[w] != -1 && level[w] > level[v] + 1) {
                    level[w] = level[v] + 1;
                }
            }
            ++k;
        }
    }

    {
        int stride = (src % 3) + 1;
        int p = 0;
        while (p < n) {
            if (level[p] >= 0) {
                score += (long long)level[p] * (long long)(p + 1);
            }
            p += stride;
        }
    }

    *score_out = score;
    return -1;
}
#endif

/* ===== RVV optimized function from the dataset response ===== */
int explore_stride_frontier(const int *step, const int *weight, int n, int src, int dest, int max_jump, int *level, int *queue, long long *score_out)
{
    int i = 0;
    int head = 0;
    int tail = 0;
    long long score = 0;

    if (step == 0 || weight == 0 || level == 0 || queue == 0 || score_out == 0 || n <= 0) {
        return -1;
    }
    if (src < 0 || src >= n || dest < 0 || dest >= n) {
        return -1;
    }
    if (max_jump < 0) {
        max_jump = 0;
    }

    const int stride = (src % 3) + 1;
    const ptrdiff_t stride_bytes = (ptrdiff_t)stride * (ptrdiff_t)sizeof(int);

    while (i < n) {
        size_t vl = __riscv_vsetvl_e32m1((size_t)(n - i));
        vint32m1_t vneg1 = __riscv_vmv_v_x_i32m1(-1, vl);
        __riscv_vse32_v_i32m1(level + i, vneg1, vl);
        i += (int)vl;
    }

    queue[tail++] = src;
    level[src] = 0;

    while (head < tail) {
        int v = queue[head++];
        int jump = step[v];
        int neighbors[3];
        int k = 0;

        if (jump < 0) {
            jump = -jump;
        }
        if (jump > max_jump) {
            jump = max_jump;
        }

        neighbors[0] = v - jump;
        neighbors[1] = v + jump;
        neighbors[2] = v + 1;

        while (k < 3) {
            int w = neighbors[k];
            if (w >= 0 && w < n) {
                int diff = *(weight + w) - *(weight + v);
                if (diff < 0) {
                    diff = -diff;
                }

                if (level[w] == -1 && diff <= max_jump + k) {
                    int next_level = level[v] + 1;
                    level[w] = next_level;
                    queue[tail++] = w;
                    score += (long long)(*(weight + w)) * (long long)(next_level + 1);

                    if (w == dest) {
                        size_t vl_acc = __riscv_vsetvl_e32m1((size_t)-1);
                        size_t vl64 = __riscv_vsetvl_e64m2(vl_acc);
                        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl64);

                        int ppos = 0;
                        while (ppos < n) {
                            size_t remain = ((size_t)(n - 1 - ppos) / (size_t)stride) + 1;
                            size_t vl = __riscv_vsetvl_e32m1(remain);

                            vint32m1_t vlev = __riscv_vlse32_v_i32m1((const int32_t *)(level + ppos), stride_bytes, vl);
                            vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vlev, 0, vl);
                            vacc = __riscv_vwadd_wv_i64m2(vacc, vclamp, vl);

                            ppos += (int)vl * stride;
                        }

                        size_t vl_red = __riscv_vsetvl_e64m2(vl_acc);
                        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
                        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vl_red);
                        int64_t sum = 0;
                        __riscv_vse64_v_i64m1(&sum, vred, 1);
                        score += (long long)sum;

                        *score_out = score;
                        return level[w];
                    }
                } else if (level[w] != -1 && level[w] > level[v] + 1) {
                    level[w] = level[v] + 1;
                }
            }
            ++k;
        }
    }

    {
        size_t vl_acc = __riscv_vsetvl_e32m1((size_t)-1);
        size_t vl64 = __riscv_vsetvl_e64m2(vl_acc);
        vint64m2_t vacc = __riscv_vmv_v_x_i64m2(0, vl64);

        int ppos = 0;
        while (ppos < n) {
            size_t remain = ((size_t)(n - 1 - ppos) / (size_t)stride) + 1;
            size_t vl = __riscv_vsetvl_e32m1(remain);

            vint32m1_t vlev = __riscv_vlse32_v_i32m1((const int32_t *)(level + ppos), stride_bytes, vl);
            vint32m1_t vclamp = __riscv_vmax_vx_i32m1(vlev, 0, vl);
            vint64m2_t vlev64 = __riscv_vwadd_vx_i64m2(vclamp, 0, vl);

            vuint32m1_t vid = __riscv_vid_v_u32m1(vl);
            vuint32m1_t vidx = __riscv_vmul_vx_u32m1(vid, (uint32_t)stride, vl);
            vidx = __riscv_vadd_vx_u32m1(vidx, (uint32_t)(ppos + 1), vl);
            vint32m1_t vidx32 = __riscv_vreinterpret_v_u32m1_i32m1(vidx);
            vint64m2_t vidx64 = __riscv_vwadd_vx_i64m2(vidx32, 0, vl);

            vint64m2_t vprod = __riscv_vmul_vv_i64m2(vlev64, vidx64, vl);
            vacc = __riscv_vadd_vv_i64m2(vacc, vprod, vl);

            ppos += (int)vl * stride;
        }

        size_t vl_red = __riscv_vsetvl_e64m2(vl_acc);
        vint64m1_t vzero1 = __riscv_vmv_v_x_i64m1(0, 1);
        vint64m1_t vred = __riscv_vredsum_vs_i64m2_i64m1(vacc, vzero1, vl_red);
        int64_t sum = 0;
        __riscv_vse64_v_i64m1(&sum, vred, 1);
        score += (long long)sum;
    }

    *score_out = score;
    return -1;
}
