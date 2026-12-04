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

(* The proofs of FlambdaReaperNeverReturnsScheduleSpec.v: those of
   FlambdaReaperNeverReturnsProofs.v with the checks of the tables of the
   schedule in place of those of a least solution. Nothing here needs
   review. *)

From Stdlib Require Import ZArith List Bool Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaMapProofs FlambdaSemanticsSpec FlambdaSemanticsProofs
  FlambdaWellFormedSpec FlambdaReaperGraphSpec FlambdaReaperTraversal
  FlambdaReaperSolution FlambdaReaperFlowSpec FlambdaReaperRebuild
  FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeastSpec FlambdaReaperUnboxingRefinesCallsSpec
  FlambdaReaperSolutionProofs FlambdaReaperNeverReturnsSpec
  FlambdaReaperScheduleSpec FlambdaReaperNeverReturnsScheduleSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildSpec
  FlambdaReaperUnboxingRefinesSpec FlambdaReaperCallingConventionsSpec.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs FlambdaReaperRebuildProofs
  FlambdaReaperWrapperProofs FlambdaReaperLeastProofs
  FlambdaReaperUnboxingRefinesCallsProofs FlambdaReaperWrapperSpec
  FlambdaReaperWrapperAutoProofs FlambdaReaperUnboxingRefinesClosuresSpec
  FlambdaReaperUnboxingRefinesClosuresProofs FlambdaReaperScheduleProofs
  FlambdaReaperNeverReturnsProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules. *)
Module SC.
  Import FlambdaReaperScheduleProofs.
  Abbreviation reached_support := reached_support (only parsing).
  Abbreviation reached_reading_field := reached_reading_field
    (only parsing).
  Abbreviation next_stage_incl := next_stage_incl (only parsing).
  Abbreviation next_stage_concludes := next_stage_concludes (only parsing).
  Abbreviation holds_empty := holds_empty (only parsing).
  Abbreviation schedule_apply_widgets := schedule_apply_widgets
    (only parsing).
  Abbreviation schedule_field_used_exact := schedule_field_used_exact
    (only parsing).
End SC.

Module WA.
  Import FlambdaReaperWrapperAutoProofs.
  Abbreviation alias_in := alias_in (only parsing).
  Abbreviation propagate_in := propagate_in (only parsing).
  Abbreviation if_any_source_in := if_any_source_in (only parsing).
  Abbreviation accessor_in := accessor_in (only parsing).
  Abbreviation constructor_in := constructor_in (only parsing).
  Abbreviation parameter_in := parameter_in (only parsing).
  Abbreviation any_source_of := any_source_of (only parsing).
  Abbreviation unit_known := KnownWitnesses.unit_known (only parsing).
  Abbreviation known_fact := KnownWitnesses.known_fact (only parsing).
End WA.

Module LP.
  Import FlambdaReaperLeastProofs.
  Abbreviation read_only := read_only (only parsing).
  Abbreviation ro_alias := ro_alias (only parsing).
  Abbreviation ro_propagate := ro_propagate (only parsing).
  Abbreviation ro_if_any_source := ro_if_any_source (only parsing).
  Abbreviation ro_accessor := ro_accessor (only parsing).
  Abbreviation ro_parameter_to := ro_parameter_to (only parsing).
  Abbreviation ro_parameter_base := ro_parameter_base (only parsing).
  Abbreviation ro_constructor := ro_constructor (only parsing).
  Abbreviation only_read_into_read_only := only_read_into_read_only
    (only parsing).
  Abbreviation traverse_widgets_read_only := traverse_widgets_read_only
    (only parsing).
  Abbreviation into_nodes := AutoWidgets.into_nodes (only parsing).
End LP.

Module NRP.
  Import FlambdaReaperNeverReturnsProofs.
  Abbreviation code_live_return := code_live_return (only parsing).
  Abbreviation keys_and_groups_codes := keys_and_groups_codes (only parsing).
  Abbreviation unchecked_parts := unchecked_parts (only parsing).
  Abbreviation unchecked_checked := unchecked_checked (only parsing).
  Abbreviation unchecked_code_body := unchecked_code_body (only parsing).
  Abbreviation call_ok_known := call_ok_known (only parsing).
  Abbreviation repr_unchecked_parts := repr_unchecked_parts (only parsing).
  Abbreviation repr_unchecked_checked := repr_unchecked_checked
    (only parsing).
  Abbreviation repr_unchecked_code_body := repr_unchecked_code_body
    (only parsing).
  Abbreviation repr_call_known := repr_call_known (only parsing).
  Abbreviation well_formed_exn := well_formed_exn (only parsing).
  Abbreviation term_calls := term_calls (only parsing).
  Abbreviation code_checked := code_checked (only parsing).
  Abbreviation rebuild_unbox_fixed_observably_never_returns :=
    RCP.rebuild_unbox_fixed_observably_never_returns (only parsing).
  Abbreviation rebuild_unbox_fixed_refines_cc_never_returns :=
    RCP.rebuild_unbox_fixed_refines_cc_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_observably_never_returns :=
    RCL.rebuild_repr_fixed_observably_never_returns (only parsing).
  Abbreviation rebuild_repr_fixed_refines_cc_never_returns :=
    RCL.rebuild_repr_fixed_refines_cc_never_returns (only parsing).
End NRP.
Import NRP.

Abbreviation known := (Field_call_witness Known_arity_code_pointer).

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* ======================================================================== *)
(* [check_known_witnesses]                                                  *)
(* ======================================================================== *)

Section Known.

Variable a : acc.
Variable is_local : field -> bool.
Variable T : tables.
Hypothesis Hloc : is_local_slots_only is_local.
Hypothesis Hsched : schedule_solution is_local (facts_of_list (acc_facts a)) T.
Hypothesis Hkf : ∀ id cd fct,
  (id, cd) ∈ acc_code_deps a -> fct ∈ acc_facts a ->
  cd_known_arity_call_witness cd ∈ LP.into_nodes fct ->
  WA.known_fact id cd fct.
Hypothesis Hcons : ∀ b from,
  Fact_constructor b known from ∈ acc_facts a ->
  (∃ id cd, (id, cd) ∈ acc_code_deps a
            ∧ from = cd_known_arity_call_witness cd)
  ∨ Fact_any_source from ∈ acc_facts a.

Abbreviation F := (facts_of_list (acc_facts a)).
Abbreviation G := (graph_of_facts F).

Lemma known_not_local_s : is_local known = false.
Proof.
  destruct (is_local known) eqn:E; [ | reflexivity ].
  destruct (Hloc _ E) as [(w & Hw) | (fs & Hfs)]; discriminate.
Qed.

(* A stage with a tuple has every input any source. *)
Lemma inputs_in (U : tables) (b : atom) (x : node) :
  reached is_local F U -> holds (solution_of_tables U) b = true ->
  x ∈ f_any_source F -> mem_node x (t_any_source U) = true.
Proof.
  intros HU Hb Hx. destruct HU as [ | f s U0 U HU0 Hn].
  - rewrite SC.holds_empty in Hb. discriminate Hb.
  - apply (SC.next_stage_concludes _ _ _ _ _ _ (Atom_any_source x) Hn).
    apply cn_any_source_input. exact Hx.
Qed.

(* Nothing is aliased into the witness of known arity of a code dep. *)
Lemma no_alias_into_known_s (U : tables) (id : code_id) (cd : code_dep)
    (from : node) :
  reached is_local F U -> (id, cd) ∈ acc_code_deps a ->
  mem_pair (cd_known_arity_call_witness cd) from (t_alias U) = false.
Proof.
  intros HU Hin.
  destruct (mem_pair (cd_known_arity_call_witness cd) from (t_alias U))
    eqn:E; [ exfalso | reflexivity ].
  destruct (SC.reached_support is_local F U HU
              (Atom_alias (cd_known_arity_call_witness cd) from) E)
    as (f & s & V & HV & _ & Hc).
  pose proof (fun fct => Hkf id cd fct Hin) as Hk.
  inversion Hc; subst; unfold_rels;
    try match goal with
    | H : mem_field_node ?r _ (t_reading_field V) = true |- _ =>
        destruct (SC.reached_reading_field _ _ _ _ _ HV H)
          as (b0 & Hb0 & _)
    end;
    match goal with
    | H : (_, _) ∈ f_alias _ |- _ =>
      exact (Hk _ (WA.alias_in _ _ _ H) (or_introl eq_refl))
    | H : (_, _, _) ∈ f_propagate _ |- _ =>
      exact (Hk _ (WA.propagate_in _ _ _ _ H) (or_introl eq_refl))
    | H : (_, _, _) ∈ f_alias_if_any_source _ |- _ =>
      exact (Hk _ (WA.if_any_source_in _ _ _ _ H) (or_introl eq_refl))
    | H : (_, _, cd_known_arity_call_witness cd) ∈ f_parameter _ |- _ =>
      exact (Hk _ (WA.parameter_in _ _ _ _ H) (or_intror (or_introl eq_refl))
               eq_refl)
    | H : (cd_known_arity_call_witness cd, _, _) ∈ f_accessor _ |- _ =>
      exact (Hk _ (WA.accessor_in _ _ _ _ H) (or_introl eq_refl))
    end.
Qed.

(* The one source of the witness of known arity of a code dep is
   itself. *)
Lemma known_sources_s (U : tables) (id : code_id) (cd : code_dep)
    (s : node) :
  reached is_local F U -> (id, cd) ∈ acc_code_deps a ->
  mem_pair (cd_known_arity_call_witness cd) s (t_sources U) = true ->
  s = cd_known_arity_call_witness cd.
Proof.
  intros HU Hin Hs.
  destruct (SC.reached_support is_local F U HU
              (Atom_sources (cd_known_arity_call_witness cd) s) Hs)
    as (f & s0 & V & HV & _ & Hc).
  inversion Hc; subst; unfold_rels; try reflexivity.
  match goal with
  | H : mem_pair (cd_known_arity_call_witness cd) ?from (t_alias V) = true
    |- _ => rewrite (no_alias_into_known_s V id cd from HV Hin) in H;
            discriminate H
  end.
Qed.

Section Widget.

Variable x n : node.
Hypothesis Hacc : (x, known, n) ∈ f_accessor F.
Hypothesis Hro : LP.read_only F x known n true.

(* An alias of a node read off [n] with the field of known arity is
   concluded from a constructor of that field, or comes with any source
   of the node. *)
Lemma widget_alias_s (U : tables) :
  reached is_local F U ->
  ∀ from : node,
    mem_pair x from (t_alias U) = true ->
    (∃ b : node, (b, known, from) ∈ f_constructor F)
    ∨ mem_node x (t_any_source U) = true.
Proof.
  pose proof known_not_local_s as Hknown.
  induction 1 as [ | f s U U' HU IH Hn]; intros from Hal.
  - cbn in Hal. discriminate Hal.
  - apply (proj1 (Hn (Atom_alias x from))) in Hal as [Hal | Hc].
    + destruct (IH from Hal) as [H | H]; [ left; exact H | right ].
      exact (SC.next_stage_incl _ _ _ _ _ _ (Atom_any_source x) Hn H).
    + inversion Hc; subst; unfold_rels.
      * exfalso. eapply (LP.ro_alias _ _ _ _ _ Hro). eassumption.
      * exfalso. eapply (LP.ro_propagate _ _ _ _ _ Hro). eassumption.
      * match goal with
        | H : (_, x, _) ∈ f_alias_if_any_source F |- _ =>
            destruct (LP.ro_if_any_source _ _ _ _ _ Hro _ _ H) as [_ ->]
        end.
        right.
        apply (SC.next_stage_concludes _ _ _ _ _ _ (Atom_any_source x) Hn).
        eapply cn_any_source_accessor; unfold_rels;
          first [ reflexivity | eassumption ].
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
        end.
        left. eexists. eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
        end.
        congruence.
      * exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Hro). eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
        end.
        left. eexists. eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hro _ _ H) as [-> ->]
        end.
        congruence.
      * match goal with
        | H : mem_field_node ?r x (t_reading_field U) = true |- _ =>
            destruct (SC.reached_reading_field _ _ _ _ _ HU H)
              as (b0 & Hb0 & Hl)
        end.
        destruct (LP.ro_accessor _ _ _ _ _ Hro _ _ Hb0) as [-> ->].
        congruence.
      * exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Hro). eassumption.
Qed.

(* The sources of [x] are witnesses of known arity of code deps. *)
Lemma known_source_s (s : node) :
  (x, s) ∈ t_sources T ->
  ∃ id cd, (id, cd) ∈ acc_code_deps a ∧ s = cd_known_arity_call_witness cd.
Proof.
  intros Hs. apply (proj2 (mem_pair_In _ _ _)) in Hs.
  destruct (SC.reached_support is_local F T (proj1 Hsched)
              (Atom_sources x s) Hs)
    as (f & s0 & V & HV & _ & Hc).
  inversion Hc; subst; unfold_rels.
  - exfalso. eapply (LP.ro_constructor _ _ _ _ _ Hro). eassumption.
  - exfalso. eapply (LP.ro_parameter_base _ _ _ _ _ Hro). eassumption.
  - match goal with
    | Hal : mem_pair x ?from (t_alias V) = true,
      Hsf : mem_pair ?from s (t_sources V) = true,
      Hgf : mem_node ?from (t_any_source V) = false,
      Hgx : mem_node x (t_any_source V) = false |- _ =>
        destruct (widget_alias_s V HV from Hal) as [(b & Hb) | Hax];
        [ | rewrite Hax in Hgx; discriminate Hgx ];
        destruct (Hcons _ _ (WA.constructor_in _ _ _ _ Hb))
          as [(id & cd & Hin & ->) | Hany];
        [ exists id, cd; split; [ exact Hin | ];
          exact (known_sources_s V id cd s HV Hin Hsf)
        | rewrite (inputs_in V (Atom_sources from s) _ HV Hsf
                     (WA.any_source_of _ _ Hany)) in Hgf;
          discriminate Hgf ]
    end.
Qed.

End Widget.

Lemma known_witnesses_s :
  check_widgets_read_only F = true ->
  FlambdaReaperWrapperSpec.check_known_witnesses F T (acc_code_deps a)
  = true.
Proof.
  intros Hro. unfold check_widgets_read_only in Hro.
  rewrite forallb_forall in Hro.
  unfold FlambdaReaperWrapperSpec.check_known_witnesses.
  apply andb_true_intro. split.
  - apply forallb_forall. intros [[x f] n] Hacc. cbv beta iota.
    destruct (field_eqb f known) eqn:Ef; [ | reflexivity ].
    apply field_eqb_eq in Ef. subst f. cbn [negb orb].
    pose proof (Hro _ Hacc) as Hrx. cbv beta iota in Hrx.
    rewrite field_eqb_refl in Hrx. cbn [negb orb] in Hrx.
    apply LP.only_read_into_read_only in Hrx.
    apply forallb_forall. intros [x' s] Hs. cbv beta iota.
    destruct (node_eqb x' x) eqn:Ex; [ | reflexivity ].
    apply node_eqb_eq in Ex. subst x'.
    destruct (mem_node s (t_has_source T)); [ | reflexivity ].
    cbn [negb orb].
    destruct (known_source_s x n Hacc Hrx s Hs) as (id & cd & Hin & ->).
    apply existsb_exists. exists (id, cd). split; [ exact Hin | ].
    apply node_eqb_refl.
  - apply forallb_forall. intros [id cd] Hin. apply forallb_forall.
    intros [[w f] r] Hcw. cbv beta iota.
    destruct (node_eqb w (cd_known_arity_call_witness cd)) eqn:Ew;
      [ | reflexivity ].
    apply node_eqb_eq in Ew. subst w. cbn [negb orb].
    pose proof (Hkf id cd _ Hin (WA.constructor_in _ _ _ _ Hcw)
                  (or_introl eq_refl)) as Hk.
    destruct f as [ | | | | | | | [ i | ] | ]; try reflexivity;
      cbn [WA.known_fact] in Hk.
    + rewrite Hk. apply node_eqb_refl.
    + rewrite Hk. apply node_eqb_refl.
Qed.

End Known.

Theorem schedule_known_witnesses : schedule_known_witnesses_statement.
Proof.
  intros is_local u e T Hloc Hsched.
  destruct (WA.unit_known Auto u e) as [Hkf Hcons].
  pose proof (LP.traverse_widgets_read_only u e) as Hro.
  unfold unit_code_deps.
  rewrite traverse_unit_acc_facts in Hsched, Hro |- *.
  exact (known_witnesses_s _ is_local T Hloc Hsched Hkf Hcons Hro).
Qed.

(* ======================================================================== *)
(* The checks of the tables of the schedule                                 *)
(* ======================================================================== *)

(* The three checks that FlambdaReaperNeverReturnsProofs reads of a least
   solution ([least_either_checks]). *)
Lemma schedule_checks (is_local : field -> bool) (u : unit_interface)
    (e : expr) (T : tables) :
  is_local_slots_only is_local ->
  schedule_solution is_local (traverse_unit Auto u e) T ->
  closed is_local (graph_of_facts (traverse_unit Auto u e))
    (solution_of_tables T)
  ∧ FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true
  ∧ FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true.
Proof.
  intros Hloc Hs. split; [ | split ].
  - exact (check_closed_sound is_local _ T (proj2 Hs)).
  - exact (SC.schedule_apply_widgets is_local _ T Hloc Hs
             (LP.traverse_widgets_read_only u e)).
  - exact (schedule_known_witnesses is_local u e T Hloc Hs).
Qed.

(* ======================================================================== *)
(* The fragment with the check                                              *)
(* ======================================================================== *)

(* The lemmas of FlambdaReaperNeverReturnsProofs.v of that name without
   [sched_], with the three checks in place of a least solution. *)
Lemma sched_unit_codes_checked (is_local : field -> bool) (u : unit_interface)
    (e : expr) (T : tables) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  exn_handlers_well_formed e = true ->
  keys_and_groups_ok e = true ->
  closed is_local (graph_of_facts (traverse_unit Auto u e))
    (solution_of_tables T)
  ∧ FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true
  ∧ FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true ->
  (∀ id c, (id, c) ∈ unit_codes e ->
     ∀ ap, ap ∈ term_calls (code_body c) ->
     ∀ id', code_id_actually_called (traverse_unit Auto u e)
              (solution_of_tables T) ap
            = Some id' ->
     ∃ md, lookup id' (bound_code_metadata e) = Some md
           ∧ ap_return_arity ap = cm_result_arity md) ->
  ∀ id c, (id, c) ∈ unit_codes e ->
    code_checked (traverse_unit Auto u e) (solution_of_tables T)
      (unit_code_deps Auto u e) (bound_code_metadata e)
      (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
      id c.
Proof.
  intros Hloc Hfrag Hewf Hkg Hleast Hknown_calls.
  destruct Hleast as (Hclosed & Hwid & Hknown).
  set (F := traverse_unit Auto u e) in *.
  set (S := solution_of_tables T) in *.
  set (cds := unit_code_deps Auto u e) in *.
  set (codes := bound_code_metadata e) in *.
  set (nr := used_never_returns S cds) in *.
  destruct (FlambdaReaperWrapperProofs.unit_facts Auto u e True Hfrag
              (or_introl I))
    as (noted & deps & Hedges & Hconsts & _ & Hnodup & Hids).
  pose proof (fun id c Hc =>
                proj1 (FlambdaReaperWrapperProofs.unit_codes_edges
                         _ _ _ _ _ _ _ _ _)
                  e None (unit_conts u) Hedges id c Hc) as Hcode_edges.
  assert (Hnd : NoDup (map fst (unit_codes e))).
  { rewrite (proj1 FlambdaReaperRebuildProofs.unit_codes_ids e).
    apply distinct_NoDup. unfold in_flow_fragment in Hfrag.
    apply andb_true_iff in Hfrag as [_ Hd]. exact Hd. }
  intros id c Hin.
  pose proof (Hcode_edges id c Hin) as Hce.
  split.
  { destruct c as [params mc ret exn md body].
    cbn [FlambdaReaperFlowProofs.code_edges] in Hce.
    destruct Hce as (_ & _ & _ & _ & _ & _ & _ & _ & _ & _ & Hbs & _).
    exact Hbs. }
  destruct (nr id) eqn:Hnr; [ cbn [negb orb] | reflexivity ].
  apply negb_true_iff.
  refine (code_live_return is_local u e T Hloc Hclosed Hwid Hknown True
            noted deps Hconsts Hnodup Hids Hcode_edges id c Hin _ _ _ Hnr).
  - exact (proj1 FlambdaReaperRebuildProofs.unit_codes_exn_wf e Hewf id c
             Hin).
  - exact (proj1 keys_and_groups_codes e Hkg id c Hin).
  - (* A call of known code expects the results of that code. *)
    intros ap Hap id' cd Hcall Hcd.
    destruct (Hknown_calls id c Hin ap Hap id' Hcall) as (md & Hmd & Hra).
    destruct (proj1 FlambdaReaperWrapperProofs.unit_codes_names e id'
                (Hids id' (in_map fst _ _ Hcd)))
      as [(c' & Hin') _].
    unfold codes in Hmd.
    rewrite (FlambdaReaperRebuildProofs.lookup_bound_code_metadata e id' c'
               Hnd Hin') in Hmd.
    injection Hmd as <-.
    pose proof (Hcode_edges id' c' Hin') as Hce'.
    destruct c' as [p' mc' ret' exn' md' body'].
    cbn [FlambdaReaperFlowProofs.code_edges] in Hce'.
    destruct Hce' as (cd' & Hcd' & _ & _ & _ & _ & Hlen' & _).
    pose proof (FlambdaReaperFlowProofs.lookup_nodup_in _ _ _ Hnodup Hcd)
      as L1.
    pose proof (FlambdaReaperFlowProofs.lookup_nodup_in _ _ _ Hnodup Hcd')
      as L2.
    rewrite L1 in L2. injection L2 as <-.
    cbn [metadata_of_code] in Hra. rewrite Hra, Hlen'. apply le_n.
Qed.

Lemma sched_unit_checked (is_local : field -> bool) (u : unit_interface)
    (e : expr) (T : tables) (cc : node -> bool)
    (unboxed : list (node * unboxed_fields)) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  exn_handlers_well_formed e = true ->
  keys_and_groups_ok e = true ->
  closed is_local (graph_of_facts (traverse_unit Auto u e))
    (solution_of_tables T)
  ∧ FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true
  ∧ FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true ->
  calls_unchecked_expr (traverse_unit Auto u e) (solution_of_tables T) cc
    (unit_code_deps Auto u e) (static_names code_ids_bound e)
    (bound_code_metadata e) unboxed
    (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
    [] [] e
  = true ->
  FlambdaReaperUnboxingRefinesCallsSpec.calls_expr (traverse_unit Auto u e)
    (solution_of_tables T) cc (unit_code_deps Auto u e)
    (static_names code_ids_bound e) (bound_code_metadata e) unboxed
    (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
    [] [] e
  = true.
Proof.
  intros Hloc Hfrag Hewf Hkg Hleast Hun.
  set (F := traverse_unit Auto u e) in *.
  set (S := solution_of_tables T) in *.
  set (cds := unit_code_deps Auto u e) in *.
  set (ids := static_names code_ids_bound e) in *.
  set (codes := bound_code_metadata e) in *.
  set (nr := used_never_returns S cds) in *.
  destruct (proj1 (unchecked_parts F S cc cds ids codes unboxed nr) e [] []
              Hun)
    as [Hcodes _].
  refine (proj1 (unchecked_checked F S cc cds ids codes unboxed nr) e [] []
            Hun _).
  refine (sched_unit_codes_checked is_local u e T Hloc Hfrag Hewf Hkg Hleast _).
  intros id c Hin ap Hap id' Hcall.
  destruct (unchecked_code_body F S cc cds ids codes unboxed nr id c
              (Hcodes id c Hin))
    as (kinds & C & Hbody).
  destruct (proj2 (proj1 (unchecked_parts F S cc cds ids codes unboxed nr)
                     _ _ _ Hbody) ap Hap)
    as (kinds' & C' & Hok).
  exact (call_ok_known F S cc cds ids codes unboxed nr kinds' C' ap id' Hok
           Hcall).
Qed.

Lemma sched_unit_repr_checked (is_local : field -> bool) (u : unit_interface)
    (e : expr) (T : tables) (cc : node -> bool)
    (unboxed : list (node * unboxed_fields))
    (changed : list (node * closure_repr)) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  exn_handlers_well_formed e = true ->
  keys_and_groups_ok e = true ->
  closed is_local (graph_of_facts (traverse_unit Auto u e))
    (solution_of_tables T)
  ∧ FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true
  ∧ FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true ->
  repr_unchecked_expr (traverse_unit Auto u e) (solution_of_tables T) cc
    (unit_code_deps Auto u e) (static_names code_ids_bound e)
    (bound_code_metadata e) unboxed changed (bound_code_my_closures e)
    (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
    [] [] e
  = true ->
  RCS.repr_expr (traverse_unit Auto u e) (solution_of_tables T) cc
    (unit_code_deps Auto u e) (static_names code_ids_bound e)
    (bound_code_metadata e) unboxed changed (bound_code_my_closures e)
    (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
    [] [] e
  = true.
Proof.
  intros Hloc Hfrag Hewf Hkg Hleast Hun.
  set (F := traverse_unit Auto u e) in *.
  set (S := solution_of_tables T) in *.
  set (cds := unit_code_deps Auto u e) in *.
  set (ids := static_names code_ids_bound e) in *.
  set (codes := bound_code_metadata e) in *.
  set (mcs := bound_code_my_closures e) in *.
  set (nr := used_never_returns S cds) in *.
  destruct (proj1 (repr_unchecked_parts F S cc cds ids codes unboxed changed
                     mcs nr) e [] [] Hun)
    as [Hcodes _].
  refine (proj1 (repr_unchecked_checked F S cc cds ids codes unboxed changed
                   mcs nr) e [] [] Hun _).
  refine (sched_unit_codes_checked is_local u e T Hloc Hfrag Hewf Hkg Hleast _).
  intros id c Hin ap Hap id' Hcall.
  destruct (repr_unchecked_code_body F S cc cds ids codes unboxed changed mcs
              nr id c (Hcodes id c Hin))
    as (kinds & C & Hbody).
  destruct (proj2 (proj1 (repr_unchecked_parts F S cc cds ids codes unboxed
                            changed mcs nr) _ _ _ Hbody) ap Hap)
    as (C' & Hok).
  exact (repr_call_known F S cc cds ids codes unboxed changed mcs nr C' ap id'
           Hok Hcall).
Qed.

Lemma sched_repr_unboxing_checked (is_local : field -> bool)
    (u : unit_interface)
    (e : expr) (T : tables) (cannot_change : list node)
    (dominated : list (node * node)) (to_unbox tcr : list node) :
  is_local_slots_only is_local ->
  in_flow_fragment e = true ->
  exn_handlers_well_formed e = true ->
  keys_and_groups_ok e = true ->
  closed is_local (graph_of_facts (traverse_unit Auto u e))
    (solution_of_tables T)
  ∧ FlambdaReaperCallingConventionsSpec.check_apply_widgets
      (traverse_unit Auto u e) T
    = true
  ∧ FlambdaReaperWrapperSpec.check_known_witnesses (traverse_unit Auto u e) T
      (unit_code_deps Auto u e)
    = true ->
  repr_unboxing_unchecked
    (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
    is_local (traverse_unit Auto u e) T cannot_change
    (unit_code_deps Auto u e) dominated to_unbox tcr e
  = true ->
  RCS.repr_unboxing_nr
    (used_never_returns (solution_of_tables T) (unit_code_deps Auto u e))
    is_local (traverse_unit Auto u e) T cannot_change
    (unit_code_deps Auto u e) dominated to_unbox tcr e
  = true.
Proof.
  intros Hloc Hfrag Hewf Hkg Hleast Hcalls.
  unfold repr_unboxing_unchecked in Hcalls. unfold RCS.repr_unboxing_nr.
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  rewrite Huses, andb_true_r.
  exact (sched_unit_repr_checked is_local u e T _ _ _ Hloc Hfrag Hewf Hkg Hleast
           Hcalls).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_never_returns_derived_observably :
  schedule_never_returns_derived_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc Hloc Hslots
    Hfrag Hany Hres Hwf Hexits Hkg Hsched Hcheck Hfue Hcc Hwid Hcalls Hreads.
  pose proof (well_formed_exn u e Hwf) as Hewf.
  apply (rebuild_unbox_fixed_observably_never_returns
           Auto is_local u e T cannot_change dominated to_unbox pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  unfold calls_unboxing_unchecked in Hcalls. unfold calls_unboxing_nr.
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  rewrite Huses, andb_true_r.
  exact (sched_unit_checked is_local u e T _ _ Hloc Hfrag Hewf Hkg
           (schedule_checks is_local u e T Hloc Hsched) Hcalls).
Qed.

Theorem schedule_never_returns_derived_refines_cc :
  schedule_never_returns_derived_refines_cc_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox pdc Hloc Hfrag Hewf
    Hkg Hsched Hcheck Hcalls Hreads.
  apply (rebuild_unbox_fixed_refines_cc_never_returns
           Auto is_local u e T cannot_change dominated to_unbox pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  unfold calls_unboxing_unchecked in Hcalls. unfold calls_unboxing_nr.
  apply andb_true_iff in Hcalls as [Hcalls Huses].
  rewrite Huses, andb_true_r.
  exact (sched_unit_checked is_local u e T _ _ Hloc Hfrag Hewf Hkg
           (schedule_checks is_local u e T Hloc Hsched) Hcalls).
Qed.

Theorem schedule_repr_never_returns_derived_observably :
  schedule_repr_never_returns_derived_observably_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox tcr pdc Hloc Hslots
    Hfrag Hany Hres Hwf Hexits Hkg Hsched Hcc Hcalls Hreads.
  pose proof (well_formed_exn u e Hwf) as Hewf.
  apply (rebuild_repr_fixed_observably_never_returns
           Auto is_local u e T cannot_change dominated to_unbox tcr pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  - exact (proj2 Hsched).
  - exact (SC.schedule_field_used_exact is_local _ T Hsched).
  - exact (proj1 (proj2 (schedule_checks is_local u e T Hloc Hsched))).
  - exact (sched_repr_unboxing_checked is_local u e T cannot_change dominated
             to_unbox tcr Hloc Hfrag Hewf Hkg
             (schedule_checks is_local u e T Hloc Hsched) Hcalls).
Qed.

Theorem schedule_repr_never_returns_derived_refines_cc :
  schedule_repr_never_returns_derived_refines_cc_statement.
Proof.
  intros is_local u e T cannot_change dominated to_unbox tcr pdc Hloc Hfrag
    Hewf Hkg Hsched Hcalls Hreads.
  apply (rebuild_repr_fixed_refines_cc_never_returns
           Auto is_local u e T cannot_change dominated to_unbox tcr pdc
           (used_never_returns (solution_of_tables T)
              (unit_code_deps Auto u e)));
    try assumption.
  - exact (proj2 Hsched).
  - exact (sched_repr_unboxing_checked is_local u e T cannot_change dominated
             to_unbox tcr Hloc Hfrag Hewf Hkg
             (schedule_checks is_local u e T Hloc Hsched) Hcalls).
Qed.
