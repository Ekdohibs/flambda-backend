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

(* The proofs of FlambdaReaperUnboxingRefinesWithin7Spec.v. Nothing here
   needs review.

   [plain_callees_used]: the callee of an alias on any source of the first
   rebuilt unit is a simple, read with the field of known arity by a node
   aliased or propagated, under a code id with a use, from a witness whose
   code id is read into a node with any usage
   (FlambdaReaperUnboxingRefinesWithin7CalleeProofs.v). The renaming of
   [plain_unit_facts] takes these facts within those of the unit up to
   poison ([facts_within_eq]), and in the least tables the use goes from
   the reader of the code id to the witness, the apply node and the callee
   ([callee_used]); a code id with a use has any usage
   ([traverse_used_code_ids] of FlambdaReaperWrapperShapeProofs.v). The
   statements with no [callees_used] premise are those of
   FlambdaReaperUnboxingRefinesWithin6Proofs.v with this premise.

   [plain_analysis_within_rebuilt_kept]: the proof of
   [plain_analysis_within_rebuilt] there, with the relation of the two
   runs that asks the arguments kept only at the calls of the term and of
   the code with a use ([plain_unit_facts_kept] of
   FlambdaReaperUnboxingRefinesWithin7SimProofs.v); [auto_kept_example] is
   computed.

   [needed_closed]: [needed_closed_graph] of
   FlambdaReaperUnboxingRefinesWithin7PoisonProofs.v pulled back by the
   renaming; [needed_used_reach_covered]: the reach reads no alias, so that
   it is that of [poisoned_tables] ([needed_reach]), as in
   FlambdaReaperUnboxingRefinesWithin6Proofs.v. [unused_parameter] is
   computed. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaValueSpec FlambdaSemanticsSpec
  FlambdaWellFormedSpec FlambdaBindersSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperFlowSpec FlambdaReaperRebuild FlambdaReaperRebuildSpec
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaUnusedStaticsSpec FlambdaReaperUnboxingRefinesSpec
  FlambdaReaperUnboxingRefinesProofs
  FlambdaReaperLeast FlambdaReaperLocalFields FlambdaReaperLocalFieldsSpec
  FlambdaReaperSolutionSpec FlambdaReaperSolutionProofs
  FlambdaReaperWrapperSpec
  FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperUnboxingRefinesReachSpec FlambdaReaperUnboxingRefinesReach2Spec
  FlambdaReaperUnboxingRefinesReach3Spec
  FlambdaReaperUnboxingRefinesNeverSpec
  FlambdaReaperUnboxingRefinesUnitFlowSpec
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin2Spec
  FlambdaReaperUnboxingRefinesWithin3Spec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin6Spec
  FlambdaReaperUnboxingRefinesWithin7Spec
  FlambdaReaperUnboxingRefinesOver2Spec
  FlambdaReaperUnboxingRefinesReach3Proofs
  FlambdaReaperUnboxingRefinesCallsProofs
  FlambdaReaperUnboxingRefinesUnitFlowProofs
  FlambdaReaperUnboxingRefinesWithinProofs
  FlambdaReaperUnboxingRefinesWithin2Proofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs
  FlambdaReaperLocalFieldsProofs FlambdaReaperCallingConventionsSpec
  FlambdaReaperCallingConventionsProofs FlambdaReaperNeverReturnsSpec
  FlambdaReaperUnboxingRefinesWithin3Proofs
  FlambdaReaperUnboxingRefinesWithin5Proofs
  FlambdaReaperUnboxingRefinesWithin6Proofs FlambdaReaperWrapperShapeProofs
  FlambdaReaperUnboxingRefinesWithin7CalleeProofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin7SimProofs
  FlambdaReaperUnboxingRefinesWithin7PoisonProofs.
From OxCamlFlambda2 Require Import FlambdaReaperLeastSpec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W3P.
  Import FlambdaReaperUnboxingRefinesWithin3Proofs.
  Abbreviation P_alias := P_alias (only parsing).
  Abbreviation unused_has_usage := unused_has_usage (only parsing).
  Abbreviation P_any_usage := P_any_usage (only parsing).
  Abbreviation inb_In := inb_In (only parsing).
  Abbreviation facts_poison_graph := facts_poison_graph (only parsing).
  Abbreviation poison_graph := poison_graph (only parsing).
  Abbreviation flow_reach2_used := flow_reach2_used (only parsing).
  Abbreviation over_reach_used := over_reach_used (only parsing).
  Abbreviation rem_reach_used := rem_reach_used (only parsing).
End W3P.
Module W5P.
  Import FlambdaReaperUnboxingRefinesWithin5Proofs.
  Abbreviation no_local_slots := no_local_slots (only parsing).
  Abbreviation auto_dead_call := auto_dead_call (only parsing).
End W5P.
Module W6P.
  Import FlambdaReaperUnboxingRefinesWithin6Proofs.
  Abbreviation renamed_unmade := renamed_unmade (only parsing).
  Abbreviation plain_analysis_within_rebuilt :=
    plain_analysis_within_rebuilt (only parsing).
  Abbreviation plain_rebuilt_flow3_refines_cc :=
    plain_rebuilt_flow3_refines_cc (only parsing).
  Abbreviation plain_rebuilt_flow3_observably_local :=
    plain_rebuilt_flow3_observably_local (only parsing).
  Abbreviation plain_rebuilt_flow3_refines_observably :=
    plain_rebuilt_flow3_refines_observably (only parsing).
  Abbreviation plain_rebuilt_never_refines_cc :=
    plain_rebuilt_never_refines_cc (only parsing).
  Abbreviation plain_rebuilt_never_observably_local :=
    plain_rebuilt_never_observably_local (only parsing).
  Abbreviation plain_rebuilt_never_refines_observably :=
    plain_rebuilt_never_refines_observably (only parsing).
  Abbreviation aliases_of_callees := aliases_of_callees (only parsing).
  Abbreviation facts_poison_of_within := facts_poison_of_within (only parsing).
  Abbreviation rebuilt_of_reads := rebuilt_of_reads (only parsing).
  Abbreviation rebuilt_flow3_refines_cc :=
    rebuilt_flow3_refines_cc (only parsing).
  Abbreviation rebuilt_flow3_observably_local :=
    rebuilt_flow3_observably_local (only parsing).
  Abbreviation rebuilt_flow3_refines_observably :=
    rebuilt_flow3_refines_observably (only parsing).
  Abbreviation rebuilt_never_refines_cc :=
    rebuilt_never_refines_cc (only parsing).
  Abbreviation rebuilt_never_observably_local :=
    rebuilt_never_observably_local (only parsing).
  Abbreviation rebuilt_never_refines_observably :=
    rebuilt_never_refines_observably (only parsing).
  Abbreviation auto_rebuilt_example := auto_rebuilt_example (only parsing).
  Abbreviation rebuilt_graph_renamed := rebuilt_graph_renamed (only parsing).
  Abbreviation dead_read := dead_read (only parsing).
End W6P.
Module W7C.
  Import FlambdaReaperUnboxingRefinesWithin7CalleeProofs.
  Abbreviation not_made := not_made (only parsing).
  Abbreviation known := known (only parsing).
  Abbreviation rebuilt_callees := rebuilt_callees (only parsing).
End W7C.
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation plain_unit_poison_reads_sim :=
    plain_unit_poison_reads_sim (only parsing).
End W6PP.
Module W7S.
  Import FlambdaReaperUnboxingRefinesWithin7SimProofs.
  Abbreviation plain_unit_facts_kept := plain_unit_facts_kept (only parsing).
End W7S.
Module W7PP.
  Import FlambdaReaperUnboxingRefinesWithin7PoisonProofs.
  Abbreviation needed_of_rebuilt := needed_of_rebuilt (only parsing).
  Abbreviation needed_poison_ok_spec := needed_poison_ok_spec (only parsing).
  Abbreviation needed_closed_graph := needed_closed_graph (only parsing).
  Abbreviation needed_local_reads_used :=
    needed_local_reads_used (only parsing).
  Abbreviation needed_reach := needed_reach (only parsing).
End W7PP.

(* ======================================================================== *)
(* The callees of the direct calls                                          *)
(* ======================================================================== *)

Section Used.

Variable F : facts.
Variable T : tables.
Variable F1 : facts.
Variable r : list (node * node).

Local Abbreviation S := (solution_of_tables T).
Local Abbreviation G := (graph_of_facts F).
Local Abbreviation rn := (renamed r).

Hypothesis HS : closed (fun _ => false) G S.
Hypothesis Hcu : check_used_code_ids T = true.
Hypothesis Hk : keys_made r.
Hypothesis Hw : facts_within_poison F T (rename_facts r F1) = true.

(* A node with a use aliased in the tables with poison is aliased in the
   tables. *)
Lemma alias_of_poison (t f : node) :
  s_has_usage S t = true ->
  s_alias (solution_of_tables (poisoned_tables F T)) t f = true ->
  s_alias S t f = true.
Proof.
  intros Ht Ha. apply (W3P.P_alias F T) in Ha as [Ha | [_ Hu]];
    [ exact Ha | ].
  rewrite (W3P.unused_has_usage F T t Hu) in Ht. discriminate Ht.
Qed.

Lemma code_id_any_usage (id : code_id) :
  s_has_usage S (Node_code_id id) = true ->
  s_any_usage S (Node_code_id id) = true.
Proof.
  intros H. unfold check_used_code_ids in Hcu. rewrite forallb_forall in Hcu.
  exact (Hcu _ (proj1 (mem_node_In _ _) H)).
Qed.

(* The use goes from the reader of the code id of the witness to the
   witness, to the apply node aliased from it, and to the callee. *)
Lemma callee_used (c aw w called : node) :
  W7C.not_made c ->
  (aw, W7C.known, c) ∈ f_accessor F1 ->
  (called, Field_code_id_of_call_witness, w) ∈ f_accessor F1 ->
  called ∈ f_any_usage F1 ->
  (w, aw) ∈ f_alias F1
  ∨ (∃ id, s_has_usage S (Node_code_id id) = true
           ∧ (Node_code_id id, w, aw) ∈ f_propagate F1) ->
  s_has_usage S c = true.
Proof.
  intros Hm H1 H2 H3 H4.
  pose proof Hw as Hw'. unfold facts_within_poison in Hw'.
  repeat rewrite andb_true_iff in Hw'.
  destruct Hw' as (((((((((((Hal & _) & Hacc) & _) & _) & _) & Hprop) & _)
                       & Hau) & _) & _) & _).
  rewrite forallb_forall in Hal, Hprop, Hau.
  assert (Ec : rn c = c) by exact (W6P.renamed_unmade r c Hk Hm).
  (* The reader of the code id. *)
  assert (Hcal : s_has_usage S (rn called) = true).
  { apply (has_usage_any _ _ _ HS).
    assert (Hin : rn called ∈ f_any_usage (rename_facts r F1))
      by (apply in_map; exact H3).
    specialize (Hau _ Hin). apply orb_true_iff in Hau as [Hau | Hau];
      [ | exact Hau ].
    apply (any_usage_input _ _ _ HS). apply mem_node_In. exact Hau. }
  (* The witness. *)
  assert (Hwit : s_has_usage S (rn w) = true).
  { apply (has_usage_accessor _ _ _ HS (rn called)
             Field_code_id_of_call_witness (rn w) Hcal).
    cbn [graph_of_facts g_accessor].
    apply (list_within_In _ _ _ Hacc).
    apply in_map_iff. exists (called, Field_code_id_of_call_witness, w).
    split; [ reflexivity | exact H2 ]. }
  (* The apply node. *)
  assert (Hal' : s_alias S (rn w) (rn aw) = true).
  { destruct H4 as [H4 | (id & Hid & H4)].
    - assert (Hin : (rn w, rn aw) ∈ f_alias (rename_facts r F1)).
      { apply in_map_iff. exists (w, aw). split; [ reflexivity | exact H4 ]. }
      specialize (Hal _ Hin). cbv beta iota in Hal.
      apply orb_true_iff in Hal as [Hal | Hal];
        [ | exact (alias_of_poison _ _ Hwit Hal) ].
      apply (alias_input _ _ _ HS). apply mem_pair_In. exact Hal.
    - assert (Ei : rn (Node_code_id id) = Node_code_id id)
        by (apply (W6P.renamed_unmade r);
            [ exact Hk | intros m; discriminate ]).
      assert (Hin : (Node_code_id id, rn w, rn aw)
                    ∈ f_propagate (rename_facts r F1)).
      { apply in_map_iff. exists (Node_code_id id, w, aw).
        split; [ cbn; rewrite Ei; reflexivity | exact H4 ]. }
      specialize (Hprop _ Hin). cbv beta iota in Hprop.
      pose proof (code_id_any_usage id Hid) as Hany.
      rewrite (W3P.P_any_usage F T), Hany in Hprop. cbn [negb orb] in Hprop.
      apply orb_true_iff in Hprop as [Hp | Hp];
        [ | exact (alias_of_poison _ _ Hwit Hp) ].
      apply (alias_propagate _ _ _ HS (Node_code_id id)); [ exact Hany | ].
      rewrite orb_false_r in Hp.
      cbn [graph_of_facts g_propagate]. exact (W3P.inb_In _ _ _ Hp). }
  pose proof (has_usage_alias _ _ _ HS _ _ Hwit Hal') as Han.
  rewrite <- Ec.
  apply (has_usage_accessor _ _ _ HS (rn aw) W7C.known (rn c) Han).
  cbn [graph_of_facts g_accessor].
  apply (list_within_In _ _ _ Hacc).
  apply in_map_iff. exists (aw, W7C.known, c).
  split; [ reflexivity | exact H1 ].
Qed.

End Used.

(* [plain_callees_used_statement] for tables that are closed and give
   any usage to each code id with a use. *)
Lemma plain_callees_used_g (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (T : tables) (cannot_change : list node)
    (pdc : bool) :
  plain_unit e = true ->
  (∀ id : code_id,
     among id (static_names code_ids_bound e) = true ->
     mem_node (Node_code_id id) cannot_change = true) ->
  plain_rebuild (traverse_unit flag u e) (solution_of_tables T) pdc
    (should_preserve_of_flag flag) e
  = true ->
  check_closed (fun _ => false) (traverse_unit flag u e) T = true ->
  FlambdaReaperWrapperSpec.check_used_code_ids T = true ->
  callees_used T
    (traverse_unit flag u (first_rebuild flag u e T cannot_change pdc))
  = true.
Proof.
  intros Hpu Hcc Hpr Hcl Hcu.
  assert (E1 : first_rebuild flag u e T cannot_change pdc
               = rebuild_unit (traverse_unit flag u e) (solution_of_tables T)
                   pdc e).
  { unfold first_rebuild, rebuild_unit_cc_from_tables.
    apply FlambdaReaperCallingConventionsProofs.rebuild_unit_cc_unchanged.
    exact Hcc. }
  destruct (plain_unit_facts flag (fun _ => false) u e T cannot_change pdc
              True (fun _ => true)
              (fun en ap _ => rebuild_arguments_le _ _ en ap)
              (unit_calls_ok_true e) Hpu Hcc Hpr Hcl)
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  pose proof (FlambdaReaperSolutionProofs.check_closed_sound _ _ T Hcl)
    as HS.
  pose proof (facts_within_eq (fun _ => false) T _ L1 L r True HF HS Hok)
    as Hw.
  rewrite <- HF1 in Hw.
  unfold callees_used. apply forallb_forall. intros [[c t] f] Hin.
  pose proof Hin as Hin'. rewrite E1 in Hin'.
  destruct (W7C.rebuilt_callees flag u e (traverse_unit flag u e)
              (solution_of_tables T) pdc Hpu c t f Hin')
    as [Hm (aw & w & called & H1 & H2 & H3 & H4)].
  rewrite <- E1 in H1, H2, H3, H4.
  pose proof (callee_used (traverse_unit flag u e) T _ r HS Hcu Hk Hw
                c aw w called Hm H1 H2 H3 H4) as Hu.
  cbv beta iota.
  destruct c; try (exfalso; exact (Hm _ eq_refl)); exact Hu.
Qed.

Theorem plain_callees_used : plain_callees_used_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr HL.
  exact (plain_callees_used_g flag u e T cannot_change pdc Hpu Hcc Hpr
           (proj1 HL)
           (FlambdaReaperWrapperShapeProofs.traverse_used_code_ids flag
              (fun _ => false) u e T W5P.no_local_slots HL)).
Qed.

(* ======================================================================== *)
(* The plain class with no premise on the callees                           *)
(* ======================================================================== *)

Theorem plain_analysis_within_rebuilt_used :
  plain_analysis_within_rebuilt_used_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hcu.
  exact (W6P.plain_analysis_within_rebuilt flag u e T cannot_change pdc Hpu
           Hcc Hpr Hco HL Hcu
           (plain_callees_used flag u e T cannot_change pdc Hpu Hcc Hpr HL)).
Qed.

Ltac used_tac :=
  match goal with
  | |- callees_used _ _ = true =>
    apply plain_callees_used; assumption
  | _ => assumption
  end.

Theorem plain_rebuilt_used_flow3_refines_cc :
  plain_rebuilt_used_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  apply (W6P.plain_rebuilt_flow3_refines_cc flag u e T cannot_change
           dominated to_unbox pdc nr); used_tac.
Qed.

Theorem plain_rebuilt_used_flow3_observably_local :
  plain_rebuilt_used_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  apply (W6P.plain_rebuilt_flow3_observably_local flag u e T cannot_change
           dominated to_unbox pdc nr); used_tac.
Qed.

Theorem plain_rebuilt_used_flow3_refines_observably :
  plain_rebuilt_used_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  apply (W6P.plain_rebuilt_flow3_refines_observably flag u e T cannot_change
           dominated to_unbox pdc nr); used_tac.
Qed.

Theorem plain_rebuilt_used_never_refines_cc :
  plain_rebuilt_used_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  apply (W6P.plain_rebuilt_never_refines_cc flag u e T cannot_change
           dominated to_unbox pdc); used_tac.
Qed.

Theorem plain_rebuilt_used_never_observably_local :
  plain_rebuilt_used_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  apply (W6P.plain_rebuilt_never_observably_local flag u e T cannot_change
           dominated to_unbox pdc); used_tac.
Qed.

Theorem plain_rebuilt_used_never_refines_observably :
  plain_rebuilt_used_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  apply (W6P.plain_rebuilt_never_refines_observably flag u e T cannot_change
           dominated to_unbox pdc); used_tac.
Qed.

(* ======================================================================== *)
(* The arguments of the calls that the first rebuild keeps                  *)
(* ======================================================================== *)

Theorem plain_analysis_within_rebuilt_kept :
  plain_analysis_within_rebuilt_kept_statement.
Proof.
  intros flag u e T cannot_change pdc Hpu Hcc Hpr Hco HL Hcu.
  pose proof (W6PP.plain_unit_poison_reads_sim flag u e T pdc Hpu Hpr HL Hcu)
    as Hreads.
  pose proof (plain_callees_used flag u e T cannot_change pdc Hpu Hcc Hpr HL)
    as Hcal.
  destruct (W7S.plain_unit_facts_kept flag (fun _ => false) u e T
              cannot_change pdc False
              (args_kept (traverse_unit flag u e) (solution_of_tables T))
              (fun en ap H => eq_ind_r (fun l => Forall2 (arg_le False) l
                                                    (ap_args ap))
                                (forall2_arg_le_refl False (ap_args ap))
                                (rebuild_arguments_kept _ _ en ap H))
              Hco Hpu Hcc Hpr (proj1 HL))
    as (r & L1 & L & HF & HF1 & Hk & Hok).
  exists r. split; [ exact (keys_made_renaming_ok r e Hk) | ].
  pose proof (W6P.aliases_of_callees r _ (traverse_unit flag u e) T Hk Hcal)
    as Hal.
  rewrite HF1 in Hal |- *. rewrite HF in HL, Hreads, Hal |- *.
  assert (Hfp : facts_poison_ok (fun _ => false) (facts_of_list L) T
                  (rename_facts r (facts_of_list L1)) = true).
  { apply W6P.facts_poison_of_within.
    - exact (facts_within_eq (fun _ => false) T _ L1 L r False eq_refl
               (FlambdaReaperSolutionProofs.check_closed_sound _ _ T
                  (proj1 HL))
               Hok).
    - exact (sites_met_from T L1 L r HL Hok). }
  unfold analysis_within_rebuilt. rewrite Hfp, andb_true_r.
  exact (W6P.rebuilt_of_reads _ _ T _ Hreads Hfp Hal).
Qed.

Ltac finish_w7 :=
  first
    [ assumption
    | exact W5P.no_local_slots
    | left; intros; reflexivity
    | match goal with
      | H : least_solution _ _ _ |- check_closed _ _ _ = true =>
        exact (proj1 H)
      end ].

Theorem plain_rebuilt_kept_flow3_refines_cc :
  plain_rebuilt_kept_flow3_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt_kept flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_flow3_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w7.
Qed.

Theorem plain_rebuilt_kept_flow3_observably_local :
  plain_rebuilt_kept_flow3_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt_kept flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_flow3_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w7.
Qed.

Theorem plain_rebuilt_kept_flow3_refines_observably :
  plain_rebuilt_kept_flow3_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc nr. intros.
  destruct (plain_analysis_within_rebuilt_kept flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_flow3_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc nr r); finish_w7.
Qed.

Theorem plain_rebuilt_kept_never_refines_cc :
  plain_rebuilt_kept_never_refines_cc_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt_kept flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_never_refines_cc flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w7.
Qed.

Theorem plain_rebuilt_kept_never_observably_local :
  plain_rebuilt_kept_never_observably_local_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt_kept flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_never_observably_local flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w7.
Qed.

Theorem plain_rebuilt_kept_never_refines_observably :
  plain_rebuilt_kept_never_refines_observably_statement.
Proof.
  intros flag u e T cannot_change dominated to_unbox pdc. intros.
  destruct (plain_analysis_within_rebuilt_kept flag u e T cannot_change pdc)
    as (r & Hok & Haw); try assumption.
  apply (W6P.rebuilt_never_refines_observably flag (fun _ => false) u e T
           cannot_change dominated to_unbox pdc r); finish_w7.
Qed.

(* ======================================================================== *)
(* Example                                                                  *)
(* ======================================================================== *)

Theorem auto_kept_example : auto_kept_example_statement.
Proof.
  destruct W5P.auto_dead_call as (Hpu & Hpr & HL & Hcu & _).
  destruct W6P.auto_rebuilt_example as (Hren & Hrb & _).
  split; [ exact Hpu | ].
  split.
  { intros id Hid. apply among_In in Hid. vm_compute in Hid.
    destruct Hid as [<- | [<- | []]]; vm_compute; reflexivity. }
  split; [ exact Hpr | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ exact HL | ].
  split; [ exact Hcu | ].
  split; [ exact Hren | exact Hrb ].
Qed.

(* ======================================================================== *)
(* Poison given only to the nodes of the first rebuilt unit                 *)
(* ======================================================================== *)

Theorem rebuilt_needed : rebuilt_needed_statement.
Proof.
  intros is_local r F1 F T Hw. unfold analysis_within_rebuilt in Hw.
  apply andb_true_iff in Hw as [Hu Hf].
  unfold analysis_within_needed. rewrite Hf, andb_true_r.
  exact (W7PP.needed_of_rebuilt is_local F T _ Hu).
Qed.

Theorem needed_closed : needed_closed_statement.
Proof.
  intros is_local r F1 F T Hw Hc Hl.
  unfold analysis_within_needed in Hw. apply andb_true_iff in Hw as [Hu Hf].
  destruct (W7PP.needed_poison_ok_spec is_local F T _ Hu)
    as (Hcu & Hcc & Hca & Haias & Harf & Harb & Hcons & Hacc).
  pose proof (W6P.rebuilt_graph_renamed is_local r F1 F T Hf) as Hg.
  pose proof (pull_tables_pulls r (needed_tables F T (rename_facts r F1)))
    as Hp.
  pose proof (check_closed_sound is_local _ _ Hc) as HS.
  split.
  - exact (closed_renamed r is_local _ _ _ _ Hp Hg
             (W7PP.needed_closed_graph is_local F T _ HS Haias Harf Harb
                Hcons Hacc Hcu Hcc Hca)).
  - exact (local_reads_used_renamed r is_local _ _ _ _ Hp Hg
             (W7PP.needed_local_reads_used is_local F T _ Hacc
                (FlambdaReaperLocalFieldsProofs.check_local_reads_used_sound
                   is_local _ _ Hl))).
Qed.

Theorem needed_used_reach_covered : needed_used_reach_covered_statement.
Proof.
  intros is_local r F1 F T e Hok Hw.
  rewrite W7PP.needed_reach.
  unfold analysis_within_needed in Hw. apply andb_true_iff in Hw as [_ Hf].
  pose proof (W3P.facts_poison_graph is_local r F1 F T Hf) as Hg.
  destruct Hg as (_ & _ & _ & Hc & _ & _ & _ & _ & _ & Has & _).
  cbn [graph_of_facts W3P.poison_graph g_constructor g_any_source] in Hc, Has.
  assert (Hc' : ∀ a f b, is_real_field f = false ->
                (a, f, b) ∈ f_constructor F1 ->
                (renamed r a, f, renamed r b) ∈ f_constructor F).
  { intros a f b Hf' Hin. destruct (Hc a f b Hin) as [H | H]; [ exact H | ].
    unfold poison_constructor_ok in H. rewrite Hf' in H.
    rewrite !andb_false_r, andb_false_l in H. discriminate H. }
  set (T' := poisoned_tables F T).
  assert (Tas : ∀ a, a ∈ t_any_source (pull_tables r T') ->
                     renamed r a ∈ t_any_source T')
    by (intros a; apply in_pull_node).
  assert (Tso : ∀ a b, (a, b) ∈ t_sources (pull_tables r T') ->
                       (renamed r a, renamed r b) ∈ t_sources T')
    by (intros a b; apply in_pull_pair).
  assert (Thu : ∀ a, a ∈ t_has_usage (pull_tables r T') ->
                     renamed r a ∈ t_has_usage T')
    by (intros a; apply in_pull_node).
  pose proof (fun id => renamed_code_id r e id Hok) as Hcid.
  apply used_reach_covered_of.
  - intros b f id Hf' Hu H.
    apply (W3P.flow_reach2_used F T b f id Hu).
    exact (flow_reach2_ren r F1 F _ T' Hc' Has Hcid Tas Tso b f id
             (renamed_variable r e f Hok Hf') H).
  - intros id H. apply (W3P.over_reach_used F T id).
    exact (over_reach_ren r F1 F _ T' Hc' Hcid Thu id H).
  - intros id H. apply (W3P.rem_reach_used F T id).
    exact (rem_reach_ren r F1 F _ T' Hc' Has Hcid Tas Tso Thu id H).
Qed.

Theorem needed_flow3_refines_cc :
  needed_flow3_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (needed_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_flow3_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc nr Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (needed_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem needed_flow3_observably_local :
  needed_flow3_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (needed_flow3_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc nr r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem needed_flow3_refines_observably :
  needed_flow3_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc nr r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (needed_flow3_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc nr r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem needed_never_refines_cc :
  needed_never_refines_cc_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hclosed Hlrs Hfrag1 Hok Hw Hcalls Hcheck.
  destruct (needed_closed is_local r _ _ T Hw Hclosed Hlrs)
    as [Hc1 Hlr1].
  exact (tables_never_refines_cc flag is_local u e T _ cannot_change
           dominated to_unbox pdc Hslots Hfrag Hclosed Hfrag1 Hc1 Hlr1
           Hcalls (needed_used_reach_covered is_local r _ _ T e Hok
              Hw) Hcheck).
Qed.

Theorem needed_never_observably_local :
  needed_never_observably_local_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hfrag Hany Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (refines_observably_refines _ _ _
           (FlambdaReaperCallingConventionsProofs
            .rebuild_cc_refines_observably_local
              flag is_local u e T cannot_change pdc Hslots Hfrag Hany
              Hrk Hwf Hone Hclosed Hlrs Hexact Hccc Hwid)
           (needed_never_refines_cc flag is_local u e T cannot_change
              dominated to_unbox pdc r Hslots Hfrag Hclosed Hlrs Hfrag1
              Hok Hw Hcalls Hcheck)).
Qed.

Theorem needed_never_refines_observably :
  needed_never_refines_observably_statement.
Proof.
  intros flag is_local u e T cannot_change dominated to_unbox pdc r
    Hslots Hproj Hfrag Hany Hrk Hwf Hone Hclosed Hexact Hccc Hwid Hfrag1 Hok
    Hw Hcalls Hcheck.
  exact (needed_never_observably_local flag is_local u e T
           cannot_change
           dominated to_unbox pdc r Hslots Hfrag Hany Hrk Hwf Hone Hclosed
           (FlambdaReaperFlowProofs.old_premise_local_reads_used flag
              is_local u e T Hslots Hproj)
           Hexact Hccc Hwid Hfrag1 Hok Hw Hcalls Hcheck).
Qed.

Theorem dead_read_needed : dead_read_needed_statement.
Proof.
  split; [ exact (proj1 (proj2 (proj2 (proj2 W6P.dead_read)))) | ].
  split; [ vm_compute; reflexivity | ].
  exact (proj2 (proj2 (proj2 (proj2 (proj2 (proj2 W6P.dead_read)))))).
Qed.

(* ======================================================================== *)
(* An unused parameter of kept code, with no any usage of the constants     *)
(* ======================================================================== *)

Theorem unused_parameter : unused_parameter_statement.
Proof.
  split; [ vm_compute; reflexivity | ].
  split.
  { intros id Hid. apply among_In in Hid. vm_compute in Hid.
    destruct Hid as [<- | []]; vm_compute; reflexivity. }
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ apply (FlambdaReaperLeastProofs.compute_least_sound (fun _ => false)
                    UnusedParamExample.facts 60); vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  split; [ vm_compute; reflexivity | ].
  intros r. unfold analysis_within_rebuilt, rebuilt_poison_ok,
    rebuilt_constants_ok.
  match goal with
  | |- context [forallb ?f (t_usages ?T)] =>
    replace (forallb f (t_usages T)) with false by (vm_compute; reflexivity)
  end.
  match goal with
  | |- context [s_any_usage ?P Node_all_constants] =>
    replace (s_any_usage P Node_all_constants) with false
      by (vm_compute; reflexivity)
  end.
  reflexivity.
Qed.
