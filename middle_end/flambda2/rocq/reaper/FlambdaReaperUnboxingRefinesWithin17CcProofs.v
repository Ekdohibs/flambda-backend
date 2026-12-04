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

(* The proofs of the statements of
   FlambdaReaperUnboxingRefinesWithin17CcSpec.v. Nothing here needs
   review.

   [trailing_code_ok] gives, of each code of the unit, what the relation
   of FlambdaReaperUnboxingRefinesWithin17CcUnitProofs.v asks
   ([kept_results_code]: decisions [map Keep ks ++ repeat Delete m],
   [kept_then_deleted_shape]); [changed_call_ok] gives, of each call of
   code that changes, that the arguments the first rebuild gives are the
   first arguments, rewritten ([changed_args_prefix]: one value to each
   parameter makes one group of each argument, [group_by_sizes_ones]),
   so each is the argument of the unit or a constant. The statement is
   then [cc_unit_facts] with any argument allowed poison, as
   FlambdaReaperUnboxingRefinesWithin10SimProofs.plain_within_sim does it
   of [plain_unit_facts]. With [trailing_call_ok], no argument is given
   poison ([trailing_call_kept], [trailing_call_changed]: an argument kept
   with a use is rewritten to itself), and the least tables give
   [analysis_within] as
   FlambdaReaperUnboxingRefinesWithin10SimProofs.plain_analysis_within_sim
   does ([cc_trailing_analysis_within]); the tables pulled from the unit's
   are then closed and cover the reach of the first rebuilt unit
   (FlambdaReaperUnboxingRefinesWithin3Proofs.analysis_within_closed,
   [analysis_within_used_reach_covered]), which is what the class with
   the return continuation described asks
   (FlambdaReaperUnboxingRefinesWithin17Proofs.ret_tables_flow3_wk). The
   examples are computed. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaWellFormedSpec
  FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast
  FlambdaReaperUnboxingRefinesReachSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin13CcSpec
  FlambdaReaperUnboxingRefinesWithin10PoisProofs
  FlambdaReaperUnboxingRefinesWithin10SimProofs
  FlambdaReaperUnboxingRefinesWithin17CcSimProofs
  FlambdaReaperUnboxingRefinesWithin17CcUnitProofs
  FlambdaReaperUnboxingRefinesWithin17CcSpec.
From OxCamlFlambda2 Require Import FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaBindersSpec FlambdaWellKindedSpec FlambdaReaperFlowSpec
  FlambdaReaperRebuildSpec FlambdaUnusedStaticsSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperLocalFields
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin16Spec.
From OxCamlFlambda2 Require FlambdaReaperNeverReturnsSpec.
From OxCamlFlambda2 Require FlambdaReaperSolutionProofs
  FlambdaReaperFlowProofs FlambdaReaperLeastProofs
  FlambdaReaperCallingConventionsSpec FlambdaReaperCallingConventionsProofs
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin4Proofs
  FlambdaReaperUnboxingRefinesWithin15SimProofs
  FlambdaReaperUnboxingRefinesWithin17Proofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W17P.
  Import FlambdaReaperUnboxingRefinesWithin17Proofs.
  Abbreviation ret_tables_flow3_wk := ret_tables_flow3_wk (only parsing).
  Abbreviation ret_tables_never_wk := ret_tables_never_wk (only parsing).
  Abbreviation well_formed_code_closed :=
    well_formed_code_closed (only parsing).
End W17P.
Module W15S.
  Import FlambdaReaperUnboxingRefinesWithin15SimProofs.
  Abbreviation kept_kinds_app := kept_kinds_app (only parsing).
  Abbreviation kept_kinds_keep := kept_kinds_keep (only parsing).
  Abbreviation kept_kinds_deleted := kept_kinds_deleted (only parsing).
End W15S.

Module UE.
  Import FlambdaReaperUnboxing.Examples.
  Abbreviation interface := interface (only parsing).
End UE.

Lemma kept_then_deleted_shape (pds : list param_decision) :
  kept_then_deleted pds = true ->
  ∃ (ks : list flambda_kind) (m : nat), pds = map Keep ks ++ repeat Delete m.
Proof.
  induction pds as [ | dd pds IH]; intros H;
    [ exists [], 0%nat; reflexivity | ].
  destruct dd as [k | ]; cbn [kept_then_deleted] in H.
  - destruct (IH H) as (ks & m & ->). exists (k :: ks), m. reflexivity.
  - exists [], (S (length pds)). cbn [map app repeat]. f_equal.
    clear IH. induction pds as [ | dd pds IH]; [ reflexivity | ].
    cbn in H. apply andb_true_iff in H as [Hd H].
    destruct dd; [ discriminate Hd | ]. cbn. f_equal. exact (IH H).
Qed.

Lemma length_kept_deleted (ks : list flambda_kind) (m : nat) :
  length (map Keep ks ++ repeat Delete m) = (length ks + m)%nat.
Proof. rewrite length_app, length_map, repeat_length. reflexivity. Qed.

(* Each code of a unit that passes [trailing_code_ok]. *)
Lemma trailing_code_kept (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (ucids : list code_id) (e : expr) :
  trailing_code_ok sol cc cds ucids e = true ->
  ∀ id params mc ret exn md body,
    Bind_code id (Code params mc ret exn md body) ∈ unit_bindings e ->
    cm_is_tupled md = false
    ∧ kept_results_code sol ucids cc cds id params md.
Proof.
  intros H id params mc ret exn md body Hin.
  unfold trailing_code_ok in H. rewrite forallb_forall in H.
  specialize (H _ Hin). cbv beta iota in H.
  apply andb_true_iff in H as [Ht H]. apply negb_true_iff in Ht.
  split; [ exact Ht | ]. unfold kept_results_code.
  destruct (code_calling_convention_change sol cc cds ucids id md)
    as [ | pds rds]; [ left; reflexivity | right ].
  apply andb_true_iff in H as [H Hl]. apply andb_true_iff in H as [H Hr].
  apply andb_true_iff in H as [Hp Hk].
  destruct (kept_then_deleted_shape pds Hp) as (ks & m & ->).
  exists ks, m, rds. split; [ reflexivity | split; [ exact Hk | ] ].
  apply Nat.leb_le in Hl. rewrite length_kept_deleted in Hl.
  split; [ exact Hl | apply Nat.eqb_eq; exact Hr ].
Qed.

(* One value to each parameter: one group of each argument. *)
Lemma group_by_sizes_ones {A : Type} :
  ∀ (ps : list (list flambda_kind)) (l : list A),
    forallb (fun kinds => Nat.eqb (length kinds) 1) ps = true ->
    length l = length ps ->
    group_by_sizes (map (@length flambda_kind) ps) l = map (fun x => [x]) l.
Proof.
  induction ps as [ | p ps IH]; intros l H Hl.
  - destruct l; [ reflexivity | discriminate Hl ].
  - cbn in H. apply andb_true_iff in H as [Hp H].
    apply Nat.eqb_eq in Hp. destruct l as [ | x l]; [ discriminate Hl | ].
    cbn [map group_by_sizes]. rewrite Hp. cbn [firstn skipn].
    f_equal. apply IH; [ exact H | cbn in Hl; lia ].
Qed.

Lemma changed_args_prefix (sol : solution) (en : rebuild_env)
    (ks : list flambda_kind) (m : nat) :
  ∀ args : list simple, length args = (length ks + m)%nat ->
    flat_map (map fst)
      (map (fun '(args, decisions) => get_args_with_kinds sol en decisions args)
         (combine (map (fun x => [x]) args)
            (map (fun d => [d]) (map Keep ks ++ repeat Delete m))))
    = map (rewrite_simple sol en) (firstn (length ks) args).
Proof.
  induction ks as [ | k ks IH]; intros args Hl.
  - cbn [map app length firstn]. cbn in Hl. revert m Hl.
    induction args as [ | a args IHa]; intros m Hl; [ reflexivity | ].
    destruct m as [ | m]; [ discriminate Hl | ].
    cbn [map repeat combine flat_map]. cbn in Hl. apply (IHa m). lia.
  - destruct args as [ | a args]; [ discriminate Hl | ].
    cbn [map app combine flat_map firstn length].
    rewrite IH by (cbn in Hl; lia).
    reflexivity.
Qed.

Lemma forall2_firstn_rewrite (sol : solution) (en : rebuild_env) :
  ∀ (n : nat) (args : list simple),
    Forall2 (arg_le (fun _ => True))
      (map (rewrite_simple sol en) (firstn n args))
      (firstn (length (map (rewrite_simple sol en) (firstn n args))) args).
Proof.
  induction n as [ | n IH]; intros args; [ constructor | ].
  destruct args as [ | s args]; [ constructor | ].
  cbn [firstn map length]. constructor; [ | apply IH ].
  unfold arg_le. destruct s as [x | sym | c]; cbn [rewrite_simple];
    [ destruct (is_var_used _ _ _) | destruct (is_symbol_used _ _) | ];
    first [ left; reflexivity
          | right; split; [ exact I | eexists; reflexivity ] ].
Qed.

(* A call that passes [changed_call_ok]. *)
Lemma changed_call_sound (F : facts) (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (ucids : list code_id)
    (codes : finite_map code_metadata) (en : rebuild_env) (ap : apply_expr)
    (pds rds : list param_decision) :
  apply_calling_convention_change F sol cc cds ucids codes ap
  = Changing_calling_convention pds rds ->
  changed_call_ok F sol cc cds ucids codes ap = true ->
  forallb is_kept rds = true
  ∧ length (unarize (arity_of_decisions rds))
    = length (unarize (ap_return_arity ap))
  ∧ Forall2 (arg_le (fun _ => True)) (changed_args sol en ap pds)
      (firstn (length (changed_args sol en ap pds)) (ap_args ap)).
Proof.
  intros Hch H. unfold changed_call_ok in H. rewrite Hch in H.
  apply andb_true_iff in H as [H Hp]. apply andb_true_iff in H as [H Hn].
  apply andb_true_iff in H as [H Ha]. apply andb_true_iff in H as [H Hs].
  apply andb_true_iff in H as [Hk Hr]. apply Nat.eqb_eq in Hr, Ha, Hn.
  split; [ exact Hk | split; [ exact Hr | ] ].
  destruct (kept_then_deleted_shape pds Hp) as (ks & m & ->).
  rewrite length_kept_deleted in Hn.
  unfold changed_args, group_by_parameter.
  rewrite (group_by_sizes_ones _ (ap_args ap) Hs Ha).
  rewrite (group_by_sizes_ones _ (map Keep ks ++ repeat Delete m) Hs)
    by (rewrite length_kept_deleted; lia).
  rewrite (changed_args_prefix sol en ks m (ap_args ap)) by lia.
  apply forall2_firstn_rewrite.
Qed.

Theorem cc_trailing_within : cc_trailing_within_statement.
Proof.
  intros flag is_local u e T cannot_change pdc Hpu Htc Hco Hpr Hcl.
  destruct (cc_unit_facts flag is_local u e T cannot_change pdc
              (fun _ => True)
              (changed_call_ok (traverse_unit flag u e) (solution_of_tables T)
                 (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
                 (static_names code_ids_bound e) (bound_code_metadata e))
              (fun en ap _ _ => rebuild_arguments_le _ _ en ap)
              (fun en ap pds rds Hch Hok =>
                 changed_call_sound _ _ _ _ _ _ en ap pds rds Hch Hok)
              Hco Hpu
              (trailing_code_kept _ _ _ _ e Htc) Hpr Hcl)
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1.
  exact (facts_within_eq is_local T _ L1 L r (fun _ => True) HF
           (FlambdaReaperSolutionProofs.check_closed_sound is_local _ T Hcl)
           Hok).
Qed.

Theorem cc_trailing_within_example : cc_trailing_within_example_statement.
Proof.
  unfold cc_trailing_within_example_statement.
  assert (Htc : trailing_code_ok (solution_of_tables CcTrailingExample.tables)
                  (fun n => mem_node n [])
                  (unit_code_deps Auto UE.interface CcTrailingExample.unit_expr)
                  (static_names code_ids_bound CcTrailingExample.unit_expr)
                  CcTrailingExample.unit_expr
                = true)
    by (vm_compute; reflexivity).
  assert (Hco : unit_calls_ok
                  (changed_call_ok
                     (traverse_unit Auto UE.interface
                        CcTrailingExample.unit_expr)
                     (solution_of_tables CcTrailingExample.tables)
                     (fun n => mem_node n [])
                     (unit_code_deps Auto UE.interface
                        CcTrailingExample.unit_expr)
                     (static_names code_ids_bound CcTrailingExample.unit_expr)
                     (bound_code_metadata CcTrailingExample.unit_expr))
                  CcTrailingExample.unit_expr
                = true)
    by (vm_compute; reflexivity).
  assert (Hpu : plain_unit CcTrailingExample.unit_expr = true)
    by (vm_compute; reflexivity).
  assert (Hpr : plain_rebuild
                  (traverse_unit Auto UE.interface CcTrailingExample.unit_expr)
                  (solution_of_tables CcTrailingExample.tables) true
                  (should_preserve_of_flag Auto) CcTrailingExample.unit_expr
                = true)
    by (vm_compute; reflexivity).
  assert (Hcl : check_closed (fun _ => false)
                  (traverse_unit Auto UE.interface CcTrailingExample.unit_expr)
                  CcTrailingExample.tables
                = true)
    by (vm_compute; reflexivity).
  split; [ vm_compute; reflexivity | ].
  split; [ exact Htc | ]. split.
  - change CcTrailingExample.facts
      with (traverse_unit Auto UE.interface CcTrailingExample.unit_expr).
    exact Hco.
  - change CcTrailingExample.facts
      with (traverse_unit Auto UE.interface CcTrailingExample.unit_expr).
    exact (cc_trailing_within Auto (fun _ => false) UE.interface
             CcTrailingExample.unit_expr CcTrailingExample.tables [] true Hpu
             Htc Hco Hpr Hcl).
Qed.

(* ======================================================================== *)
(* No argument given poison                                                 *)
(* ======================================================================== *)

Lemma simple_used_rewrite (sol : solution) (en : rebuild_env) (s : simple) :
  simple_used sol s = true -> rewrite_simple sol en s = s.
Proof.
  destruct s as [x | sym | c]; cbn [simple_used rewrite_simple]; intros H;
    [ | unfold is_symbol_used; rewrite H; reflexivity | reflexivity ].
  unfold is_var_used. destruct (kind_of_variable en x); rewrite ?H;
    reflexivity.
Qed.

Lemma firstn_length_firstn {A : Type} (k : nat) :
  ∀ l : list A, firstn (length (firstn k l)) l = firstn k l.
Proof.
  induction k as [ | k IH]; intros l; [ reflexivity | ].
  destruct l as [ | x l]; [ reflexivity | ].
  cbn [firstn length]. f_equal. apply IH.
Qed.

Lemma kept_kinds_kept_deleted (ks : list flambda_kind) (m : nat) :
  kept_kinds (map Keep ks ++ repeat Delete m) = ks.
Proof.
  rewrite W15S.kept_kinds_app, W15S.kept_kinds_keep,
    (W15S.kept_kinds_deleted (repeat Delete m)), app_nil_r;
    [ reflexivity | ].
  intros dd Hd. apply repeat_spec in Hd. exact Hd.
Qed.

(* A call that passes [trailing_call_ok], of code that changes. *)
Lemma trailing_call_changed (F : facts) (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (ucids : list code_id)
    (codes : finite_map code_metadata) (en : rebuild_env) (ap : apply_expr)
    (pds rds : list param_decision) :
  apply_calling_convention_change F sol cc cds ucids codes ap
  = Changing_calling_convention pds rds ->
  trailing_call_ok F sol cc cds ucids codes ap = true ->
  forallb is_kept rds = true
  ∧ length (unarize (arity_of_decisions rds))
    = length (unarize (ap_return_arity ap))
  ∧ Forall2 (arg_le (fun _ => False)) (changed_args sol en ap pds)
      (firstn (length (changed_args sol en ap pds)) (ap_args ap)).
Proof.
  intros Hch H. unfold trailing_call_ok in H. rewrite Hch in H.
  apply andb_true_iff in H as [Hok Hu].
  destruct (changed_call_sound F sol cc cds ucids codes en ap pds rds Hch Hok)
    as (Hk & Hr & _).
  split; [ exact Hk | split; [ exact Hr | ] ].
  unfold changed_call_ok in Hok. rewrite Hch in Hok.
  apply andb_true_iff in Hok as [H Hp]. apply andb_true_iff in H as [H Hn].
  apply andb_true_iff in H as [H Ha]. apply andb_true_iff in H as [_ Hs].
  apply Nat.eqb_eq in Ha, Hn.
  destruct (kept_then_deleted_shape pds Hp) as (ks & m & ->).
  rewrite length_kept_deleted in Hn.
  rewrite kept_kinds_kept_deleted in Hu.
  unfold changed_args, group_by_parameter.
  rewrite (group_by_sizes_ones _ (ap_args ap) Hs Ha).
  rewrite (group_by_sizes_ones _ (map Keep ks ++ repeat Delete m) Hs)
    by (rewrite length_kept_deleted; lia).
  rewrite (changed_args_prefix sol en ks m (ap_args ap)) by lia.
  rewrite forallb_forall in Hu.
  rewrite (map_ext_in (rewrite_simple sol en) (fun s => s))
    by (intros s Hs'; exact (simple_used_rewrite sol en s (Hu s Hs'))).
  rewrite map_id, firstn_length_firstn. apply forall2_arg_le_refl.
Qed.

(* A call that passes [trailing_call_ok], of code that keeps its calling
   convention. *)
Lemma trailing_call_kept (F : facts) (sol : solution) (cc : node -> bool)
    (cds : finite_map code_dep) (ucids : list code_id)
    (codes : finite_map code_metadata) (ap : apply_expr) :
  apply_calling_convention_change F sol cc cds ucids codes ap
  = Not_changing_calling_convention ->
  trailing_call_ok F sol cc cds ucids codes ap = true ->
  args_kept F sol ap = true.
Proof. intros Hn H. unfold trailing_call_ok in H. rewrite Hn in H. exact H.
Qed.

(* [cc_trailing_analysis_within_statement] for tables that pass [tables_ok]. *)
Lemma cc_trailing_analysis_within_g :
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (preserve_direct_calls : bool),
    plain_unit e = true ->
    trailing_code_ok (solution_of_tables T)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
      (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (trailing_call_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    tables_ok (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    ∃ r : list (node * node),
      renaming_ok r e = true
      ∧ analysis_within (fun _ => false) r
          (traverse_unit flag u
             (first_rebuild flag u e T cannot_change preserve_direct_calls))
          (traverse_unit flag u e) T
        = true.
Proof.
  intros flag u e T cannot_change pdc Hpu Htc Hco Hpr HL Hup.
  destruct (cc_unit_facts flag (fun _ => false) u e T cannot_change pdc
              (fun _ => False)
              (trailing_call_ok (traverse_unit flag u e)
                 (solution_of_tables T) (fun n => mem_node n cannot_change)
                 (unit_code_deps flag u e) (static_names code_ids_bound e)
                 (bound_code_metadata e))
              (fun en ap Hn Hok =>
                 eq_ind_r
                   (fun l => Forall2 (arg_le (fun _ => False)) l (ap_args ap))
                   (forall2_arg_le_refl (fun _ => False) (ap_args ap))
                   (rebuild_arguments_kept _ _ en ap
                      (trailing_call_kept _ _ _ _ _ _ ap Hn Hok)))
              (fun en ap pds rds Hch Hok =>
                 trailing_call_changed _ _ _ _ _ _ en ap pds rds Hch Hok)
              Hco Hpu
              (trailing_code_kept _ _ _ _ e Htc) Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  rewrite HF1. rewrite HF in HL, Hup |- *.
  apply (FlambdaReaperUnboxingRefinesWithin4Proofs.within_poison_analysis_within
           (fun _ => false) r (facts_of_list L1) (facts_of_list L) T Hup).
  - exact (facts_within_eq (fun _ => false) T _ L1 L r (fun _ => False)
             eq_refl
             (FlambdaReaperSolutionProofs.check_closed_sound _ _ T (proj1 HL))
             Hok).
  - exact (sites_met_from_g T L1 L r HL Hok).
Qed.

Theorem cc_trailing_analysis_within : cc_trailing_analysis_within_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Htc Hco Hpr HL Hup.
  exact (cc_trailing_analysis_within_g flag u e T cannot_change pdc Hpu Htc Hco
           Hpr (least_tables_ok _ _ HL) Hup).
Qed.

(* ======================================================================== *)
(* The class                                                                *)
(* ======================================================================== *)

Lemma no_local_slots_only : is_local_slots_only (fun _ => false).
Proof. intros f Hf. discriminate Hf. Qed.

(* [cc_trailing_ret_wk_refines_observably_statement] for tables that pass
   [tables_ok]. *)
Lemma cc_trailing_ret_wk_refines_observably_g :
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (nr : code_id -> bool) (slots : slot_kinds),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    trailing_code_ok (solution_of_tables T)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
      (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (trailing_call_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    tables_ok (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_flow3_ret_nr nr u (traverse_unit flag u e) T
      cannot_change (unit_code_deps flag u e) dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany
    Hrk Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck
    Hwk.
  destruct (cc_trailing_analysis_within_g flag u e T cannot_change pdc Hpu Htc
              Hco Hpr HL Hup)
    as (r & Hok & Haw).
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                (fun _ => false) u e T no_local_slots_only
                (or_introl (fun _ => eq_refl))) as Hlrs.
  destruct (FlambdaReaperUnboxingRefinesWithin3Proofs.analysis_within_closed
              (fun _ => false) r _ _ T Haw (proj1 HL) Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_flow3_wk flag (fun _ => false) u e T _ cannot_change
           dominated to_unbox pdc nr slots no_local_slots_only Hfrag
           (proj1 HL) Hfrag1 Hc1 Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin3Proofs
            .analysis_within_used_reach_covered
              (fun _ => false) r _ _ T e Hok Haw)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag (fun _ => false) u e T cannot_change pdc
              no_local_slots_only Hfrag Hany Hrk Hwf Hone (proj1 HL) Hlrs
              Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem cc_trailing_ret_wk_refines_observably :
  cc_trailing_ret_wk_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr slots Hfrag Hany Hrk
    Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck Hwk.
  exact (cc_trailing_ret_wk_refines_observably_g flag u e T cannot_change
           dominated to_unbox pdc nr slots Hfrag Hany Hrk Hwf Hone Hexact Hccc
           Hwid Hfrag1 Hpu Htc Hco Hpr (least_tables_ok _ _ HL) Hup Hcalls
           Hcheck Hwk).
Qed.

(* [cc_trailing_never_ret_wk_refines_observably_statement] for tables that pass
   [tables_ok]. *)
Lemma cc_trailing_never_ret_wk_refines_observably_g :
  ∀ (flag : reaper_preserve_direct_calls) (u : unit_interface) (e : expr)
    (T : tables) (cannot_change : list node) (dominated : list (node * node))
    (to_unbox : list node) (preserve_direct_calls : bool)
    (slots : slot_kinds),
    in_flow_fragment e = true ->
    any_kind_arguments e = true ->
    results_kinded [] [] e = true ->
    well_formed_unit u e = true ->
    exits_one_value u e = true ->
    check_field_used_exact (fun _ => false) (traverse_unit flag u e) T
    = true ->
    check_cc_closed (traverse_unit flag u e) T cannot_change = true ->
    FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit flag u e) T
    = true ->
    in_heap_fragment
      (first_rebuild flag u e T cannot_change preserve_direct_calls)
    = true ->
    plain_unit e = true ->
    trailing_code_ok (solution_of_tables T)
      (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
      (static_names code_ids_bound e) e
    = true ->
    unit_calls_ok
      (trailing_call_ok (traverse_unit flag u e) (solution_of_tables T)
         (fun n => mem_node n cannot_change) (unit_code_deps flag u e)
         (static_names code_ids_bound e) (bound_code_metadata e))
      e
    = true ->
    plain_rebuild (traverse_unit flag u e) (solution_of_tables T)
      preserve_direct_calls (should_preserve_of_flag flag) e
    = true ->
    tables_ok (traverse_unit flag u e) T ->
    unit_poison_ok (fun _ => false) (traverse_unit flag u e) T = true ->
    calls_unboxing_unit_never_ret_nr
      (FlambdaReaperNeverReturnsSpec.used_never_returns (solution_of_tables T)
         (unit_code_deps flag u e))
      u (traverse_unit flag u e) T cannot_change (unit_code_deps flag u e)
      dominated to_unbox e
    = true ->
    check_unboxed_reads (traverse_unit flag u e) T dominated to_unbox = true ->
    well_kinded_unit slots (unit_return u) (unit_exn u) e = true ->
    program_refines_observably e
      (rebuild_unit_unbox_fixed (traverse_unit flag u e) T cannot_change
         (unit_code_deps flag u e) dominated to_unbox preserve_direct_calls e).
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc slots Hfrag Hany
    Hrk Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck
    Hwk.
  destruct (cc_trailing_analysis_within_g flag u e T cannot_change pdc Hpu Htc
              Hco Hpr HL Hup)
    as (r & Hok & Haw).
  pose proof (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
                (fun _ => false) u e T no_local_slots_only
                (or_introl (fun _ => eq_refl))) as Hlrs.
  destruct (FlambdaReaperUnboxingRefinesWithin3Proofs.analysis_within_closed
              (fun _ => false) r _ _ T Haw (proj1 HL) Hlrs)
    as [Hc1 Hlr1].
  exact (W17P.ret_tables_never_wk flag (fun _ => false) u e T _ cannot_change
           dominated to_unbox pdc _ slots no_local_slots_only Hfrag
           (proj1 HL) Hfrag1 Hc1 Hlr1 Hcalls
           (FlambdaReaperUnboxingRefinesWithin3Proofs
            .analysis_within_used_reach_covered
              (fun _ => false) r _ _ T e Hok Haw)
           Hcheck (W17P.well_formed_code_closed u e Hwf)
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag (fun _ => false) u e T cannot_change pdc
              no_local_slots_only Hfrag Hany Hrk Hwf Hone (proj1 HL) Hlrs
              Hexact Hccc Hwid)
           Hwk).
Qed.

Theorem cc_trailing_never_ret_wk_refines_observably :
  cc_trailing_never_ret_wk_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc slots Hfrag Hany Hrk
    Hwf Hone Hexact Hccc Hwid Hfrag1 Hpu Htc Hco Hpr HL Hup Hcalls Hcheck Hwk.
  exact (cc_trailing_never_ret_wk_refines_observably_g flag u e T cannot_change
           dominated to_unbox pdc slots Hfrag Hany Hrk Hwf Hone Hexact Hccc Hwid
           Hfrag1 Hpu Htc Hco Hpr (least_tables_ok _ _ HL) Hup Hcalls Hcheck
           Hwk).
Qed.

Theorem cc_trailing_refines_example : cc_trailing_refines_example_statement.
Proof.
  unfold cc_trailing_refines_example_statement.
  change CcTrailingExample.facts
    with (traverse_unit Auto UE.interface CcTrailingExample.unit_expr).
  assert (HT : least_solution (fun _ => false)
                 (traverse_unit Auto UE.interface CcTrailingExample.unit_expr)
                 CcTrailingExample.tables)
    by (apply (FlambdaReaperLeastProofs.check_least_sound _ _ 100);
        vm_compute; reflexivity).
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  refine (cc_trailing_ret_wk_refines_observably Auto UE.interface
            CcTrailingExample.unit_expr CcTrailingExample.tables [] [] [] true
            (fun _ => false) [] _ _ _ _ _ _ _ _ _ _ _ _ _ HT _ _ _ _);
    vm_compute; reflexivity.
Qed.
