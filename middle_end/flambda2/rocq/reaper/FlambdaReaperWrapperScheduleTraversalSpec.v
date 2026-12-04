(******************************************************************************
 *                                  OxCaml                                    *
 * -------------------------------------------------------------------------- *
 *                               MIT License                                  *
 *                                                                            *
 * Copyright (c) 2026 Jane Street Group LLC                                   *
 * opensource-contacts@janestreet.com                                         *
 *                                                                            *
 * Permission is hereby granted, free of charge, to any person obtaining a    *
 * copy of this software and associated documentation files (the "Software"), *
 * to deal in the Software without restriction, including without limitation  *
 * the rights to use, copy, modify, merge, publish, distribute, sublicense,   *
 * and/or sell copies of the Software, and to permit persons to whom the      *
 * Software is furnished to do so, subject to the following conditions:       *
 *                                                                            *
 * The above copyright notice and this permission notice shall be included    *
 * in all copies or substantial portions of the Software.                     *
 *                                                                            *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR *
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,   *
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL    *
 * THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER *
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING    *
 * FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER        *
 * DEALINGS IN THE SOFTWARE.                                                  *
 ******************************************************************************)

(* The statements of FlambdaReaperWrapperShapeSpec.v,
   FlambdaReaperWrapperAutoSpec.v, FlambdaReaperWrapperUnknownSpec.v and
   FlambdaReaperWrapperDerivedSpec.v that take a least solution, for the
   tables of the compiler's schedule
   (FlambdaReaperScheduleSpec.schedule_solution) in its place.

   This file is to be reviewed: the statements, each a copy of the
   statement of the file named before it, of its name with [schedule_]
   (or, where the name would be too long, [sched_]) before it, with
   [schedule_solution] in place of [least_solution] and the other
   premises kept. The proofs are
   FlambdaReaperWrapperScheduleTraversalProofs.v, which needs no review.

   The statements of the traversal compose those of
   FlambdaReaperWrapperSpec.v, which hold of the tables of the schedule
   (FlambdaReaperWrapperScheduleSpec.v), with the checks that the
   traversal passes. Of the least solution, the checks read: that a code
   id with a use has any usage, which the tables of the schedule have
   (FlambdaReaperUnboxingRefinesClosuresScheduleSpec
   .schedule_used_code_ids_statement); [check_apply_widgets]
   (FlambdaReaperScheduleSpec.schedule_apply_widgets_statement);
   [check_known_witnesses]
   (FlambdaReaperNeverReturnsScheduleSpec
   .schedule_known_witnesses_statement); and the two checks of the calls
   of unknown arity, [check_unknown_widgets] and
   [check_unknown_witnesses] ([schedule_traverse_unknown_widgets_statement],
   [schedule_traverse_unknown_witnesses_statement]): the nodes read off a
   callee with the field of unknown arity have, at each stage, the same
   any source and sources, as for the field of known arity; and a source
   of such a node is concluded, at the stage where it is, through an
   alias concluded from a constructor of that field, which holds a
   witness of unknown arity of a code dep, whose only source is itself.
   The check of the code that never returns with [Auto]
   ([schedule_check_never_returns_auto_statement]) reads these checks and
   the statements of FlambdaReaperWrapperScheduleSpec.v, as for a least
   solution. Nothing is found false. *)

From Stdlib Require Import ZArith List Bool.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaReaperScheduleSpec.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaBindersSpec FlambdaWellFormedSpec FlambdaSemanticsSpec
  FlambdaValueSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperRebuild FlambdaReaperCallingConventions
  FlambdaReaperUnboxing FlambdaReaperLeast FlambdaReaperFlowSpec
  FlambdaReaperLeastSpec FlambdaReaperWrapperSpec FlambdaReaperWrapperShapeSpec
  FlambdaReaperWrapperAutoSpec FlambdaReaperWrapperUnknownSpec
  FlambdaReaperWrapperDerivedSpec.
From OxCamlFlambda2 Require FlambdaReaperTupledSpec
  FlambdaReaperCallingConventionsSpec.
Import ListNotations.

(* FlambdaReaperWrapperShapeSpec.v. *)

Definition schedule_arm_needs_no_source_traversal_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (max_unbox_size : nat) (lambda_lifting : bool)
    (dominated : list (node * node)) (to_unbox : list node),
    let F := traverse_unit flag u e in
    let code_deps := unit_code_deps flag u e in
    let unboxed := unit_unboxed F T dominated to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    check_cc_closed F T cannot_change = true ->
    check_dominated T dominated = true ->
    check_to_unbox_fixed is_local F T cannot_change max_unbox_size
      lambda_lifting to_unbox
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets F T = true ->
    check_known_witnesses F T code_deps = true ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat)
      (fd : decision) (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (fd, kind) ->
      arm_pair (apply_decision_at ads i kind) fd = true ->
      callee_result_has_source F T (node_of_simple (ap_callee ap)) i = false.

Definition schedule_arm_needs_no_source_auto_traversal_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (max_unbox_size : nat)
    (lambda_lifting : bool) (dominated : list (node * node))
    (to_unbox : list node),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let unboxed := unit_unboxed F T dominated to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    check_cc_closed F T cannot_change = true ->
    check_dominated T dominated = true ->
    check_to_unbox_fixed is_local F T cannot_change max_unbox_size
      lambda_lifting to_unbox
    = true ->
    check_known_witnesses F T code_deps = true ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat)
      (fd : decision) (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (fd, kind) ->
      arm_pair (apply_decision_at ads i kind) fd = true ->
      callee_result_has_source F T (node_of_simple (ap_callee ap)) i = false.

Definition schedule_indirect_arm_needs_no_source_traversal_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (max_unbox_size : nat) (lambda_lifting : bool)
    (dominated : list (node * node)) (to_unbox : list node),
    let F := traverse_unit flag u e in
    let code_deps := unit_code_deps flag u e in
    let unboxed := unit_unboxed F T dominated to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    check_cc_closed F T cannot_change = true ->
    check_dominated T dominated = true ->
    check_to_unbox_fixed is_local F T cannot_change max_unbox_size
      lambda_lifting to_unbox
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets F T = true ->
    check_known_witnesses F T code_deps = true ->
    check_unknown_widgets F T = true ->
    check_unknown_witnesses F T = true ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat) (fd : decision)
      (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap = Indirect_unknown_arity ->
      length (ap_args_arity ap) <= 1 ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (fd, kind) ->
      arm_pair (apply_decision_at ads i kind) fd = true ->
      result_has_source_at F T unknown (node_of_simple (ap_callee ap)) i
      = false.

Definition schedule_kept_result_never_unboxed_traversal_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (max_unbox_size : nat) (lambda_lifting : bool)
    (dominated : list (node * node)) (to_unbox : list node),
    let F := traverse_unit flag u e in
    let code_deps := unit_code_deps flag u e in
    let unboxed := unit_unboxed F T dominated to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    check_cc_closed F T cannot_change = true ->
    check_dominated T dominated = true ->
    check_to_unbox_fixed is_local F T cannot_change max_unbox_size
      lambda_lifting to_unbox
    = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets F T = true ->
    check_known_witnesses F T code_deps = true ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat)
      (fields : unboxed_fields) (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (Unbox fields, kind) ->
      arm_pair (apply_decision_at ads i kind) (Unbox fields) = false.

(* FlambdaReaperWrapperAutoSpec.v. *)

Definition schedule_arm_needs_no_source_auto_end_to_end_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool) (to_unbox : list node),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    check_to_unbox_fixed is_local F T cannot_change max_unbox_size
      lambda_lifting to_unbox
    = true ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat)
      (fd : decision) (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (fd, kind) ->
      arm_pair (apply_decision_at ads i kind) fd = true ->
      callee_result_has_source F T (node_of_simple (ap_callee ap)) i = false.

Definition schedule_kept_result_never_unboxed_auto_end_to_end_statement : Prop
  :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool) (to_unbox : list node),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    check_to_unbox_fixed is_local F T cannot_change max_unbox_size
      lambda_lifting to_unbox
    = true ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat)
      (fields : unboxed_fields) (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (Unbox fields, kind) ->
      arm_pair (apply_decision_at ads i kind) (Unbox fields) = false.

(* FlambdaReaperWrapperUnknownSpec.v. *)

Definition schedule_traverse_unknown_widgets_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables),
    is_local_slots_only is_local ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    check_unknown_widgets (traverse_unit flag u e) T = true.

Definition schedule_traverse_unknown_witnesses_statement : Prop :=
  ∀ (flag : reaper_preserve_direct_calls) (is_local : field -> bool)
    (u : unit_interface) (e : expr) (T : tables),
    is_local_slots_only is_local ->
    schedule_solution is_local (traverse_unit flag u e) T ->
    check_unknown_witnesses (traverse_unit flag u e) T = true.

Definition sched_indirect_arm_needs_no_source_auto_end_to_end_statement : Prop
  :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool) (to_unbox : list node),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    check_to_unbox_fixed is_local F T cannot_change max_unbox_size
      lambda_lifting to_unbox
    = true ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat) (fd : decision)
      (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap = Indirect_unknown_arity ->
      length (ap_args_arity ap) <= 1 ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (fd, kind) ->
      arm_pair (apply_decision_at ads i kind) fd = true ->
      result_has_source_at F T unknown (node_of_simple (ap_callee ap)) i
      = false.

(* FlambdaReaperWrapperDerivedSpec.v. *)

Definition schedule_arm_needs_no_source_auto_derived_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let to_unbox :=
      derive_to_unbox_fixed is_local F T cannot_change max_unbox_size
        lambda_lifting
    in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat)
      (fd : decision) (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (fd, kind) ->
      arm_pair (apply_decision_at ads i kind) fd = true ->
      callee_result_has_source F T (node_of_simple (ap_callee ap)) i = false.

Definition schedule_kept_result_never_unboxed_auto_derived_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let to_unbox :=
      derive_to_unbox_fixed is_local F T cannot_change max_unbox_size
        lambda_lifting
    in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat)
      (fields : unboxed_fields) (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (Unbox fields, kind) ->
      arm_pair (apply_decision_at ads i kind) (Unbox fields) = false.

Definition schedule_indirect_arm_needs_no_source_auto_derived_statement : Prop
  :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let to_unbox :=
      derive_to_unbox_fixed is_local F T cannot_change max_unbox_size
        lambda_lifting
    in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr) (i : nat) (fd : decision)
      (kind : flambda_kind),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap = Indirect_unknown_arity ->
      length (ap_args_arity ap) <= 1 ->
      nth_error
        (unit_callee_decisions F T cannot_change code_deps unboxed e ap) i
      = Some (fd, kind) ->
      arm_pair (apply_decision_at ads i kind) fd = true ->
      result_has_source_at F T unknown (node_of_simple (ap_callee ap)) i
      = false.

Definition schedule_fix_arm_never_returns_auto_derived_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let to_unbox :=
      derive_to_unbox_fixed is_local F T cannot_change max_unbox_size
        lambda_lifting
    in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      ap_call_kind ap <> Indirect_unknown_arity
      ∨ length (ap_args_arity ap) = 1 ->
      (∀ (id : code_id) (cd : code_dep),
         code_id_actually_called F (solution_of_tables T) ap = Some id ->
         (id, cd) ∈ code_deps ->
         length (unarize (ap_return_arity ap)) <= length (cd_return cd)) ->
      wrapper_fails_u ads
        (map fst
           (unit_callee_decisions F T cannot_change code_deps unboxed e ap))
      = true ->
      apply_never_returns F (solution_of_tables T) code_deps
        (bound_code_metadata e) ap
      = true.

Definition schedule_fix_arm_never_returns_auto_derived_full_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (max_unbox_size : nat) (lambda_lifting : bool),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let cannot_change := derive_cannot_change F T in
    let to_unbox :=
      derive_to_unbox_fixed is_local F T cannot_change max_unbox_size
        lambda_lifting
    in
    let unboxed := unit_unboxed F T (derive_dominated T) to_unbox e in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    conts_counted (unit_counts u) e = true ->
    plain_kinds e = true ->
    ∀ (ads : list decision) (ap : apply_expr),
      (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
      (ap_call_kind ap = Indirect_unknown_arity -> ap_args_arity ap <> []) ->
      (∀ (id : code_id) (cd : code_dep),
         code_id_actually_called F (solution_of_tables T) ap = Some id ->
         (id, cd) ∈ code_deps ->
         length (unarize (ap_return_arity ap)) <= length (cd_return cd)) ->
      wrapper_fails_u ads
        (map fst
           (unit_callee_decisions F T cannot_change code_deps unboxed e ap))
      = true ->
      apply_never_returns F (solution_of_tables T) code_deps
        (bound_code_metadata e) ap
      = true.

Definition schedule_check_never_returns_auto_statement : Prop :=
  ∀ (is_local : field -> bool) (u : unit_interface) (e : expr) (T : tables)
    (cannot_change : list node) (unboxed : list (node * unboxed_fields))
    (first_fresh : positive) (changed : list (node * closure_repr))
    (preserve_direct_calls : bool),
    let F := traverse_unit Auto u e in
    let code_deps := unit_code_deps Auto u e in
    let S := solution_of_tables T in
    is_local_slots_only is_local ->
    (∀ f : field, is_local f = false) ∨ projection_free e = true ->
    in_flow_fragment e = true ->
    schedule_solution is_local F T ->
    exn_handlers_well_formed e = true ->
    (∀ (ads : list decision) (ap : apply_expr),
       (ads, ap) ∈ unit_rebuilt_calls T cannot_change code_deps unboxed e ->
       (ap_call_kind ap = Indirect_unknown_arity -> ap_args_arity ap <> [])
       ∧ ∀ (id : code_id) (cd : code_dep),
           code_id_actually_called F S ap = Some id ->
           (id, cd) ∈ code_deps ->
           length (unarize (ap_return_arity ap)) <= length (cd_return cd)) ->
    ∀ (id : code_id) (c : code),
      (id, c) ∈ unit_codes e -> is_code_id_used S id = true ->
      code_never_returns S code_deps id
      && among (code_return_continuation c)
           (free_continuations_of_expr
              (code_body
                 (rebuild_code_u true F S (fun n => mem_node n cannot_change)
                    code_deps preserve_direct_calls
                    (static_names code_ids_bound e) (bound_code_metadata e)
                    unboxed first_fresh changed None id c)))
      = false.
