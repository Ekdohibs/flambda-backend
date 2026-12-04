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

(* The proofs of FlambdaReaperWrapperScheduleTraversalSpec.v: those of
   FlambdaReaperWrapperShapeProofs.v, FlambdaReaperWrapperAutoProofs.v,
   FlambdaReaperWrapperUnknownProofs.v and
   FlambdaReaperWrapperDerivedProofs.v, with the statements of
   FlambdaReaperWrapperScheduleSpec.v and the checks of the tables of the
   schedule in place of those of a least solution. The two checks of the
   calls of unknown arity are proved as those of known arity of
   FlambdaReaperScheduleProofs.v ([winv]) and
   FlambdaReaperNeverReturnsScheduleProofs.v ([known_source_s]), with the
   field of unknown arity. Nothing here needs review. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaMapSpec FlambdaWellFormedSpec FlambdaSemanticsSpec
  FlambdaReaperGraphSpec
  FlambdaReaperTraversal FlambdaReaperSolution FlambdaReaperSolutionProofs
  FlambdaReaperRebuild FlambdaReaperCallingConventions FlambdaReaperUnboxing
  FlambdaReaperLeast FlambdaReaperFlowSpec FlambdaReaperLeastSpec
  FlambdaReaperWrapperSpec FlambdaReaperWrapperShapeSpec
  FlambdaReaperWrapperAutoSpec FlambdaReaperWrapperUnknownSpec
  FlambdaReaperWrapperDerivedSpec FlambdaReaperScheduleSpec
  FlambdaReaperWrapperScheduleSpec
  FlambdaReaperWrapperScheduleTraversalSpec.
From OxCamlFlambda2 Require Import FlambdaBindersSpec.
From OxCamlFlambda2 Require FlambdaReaperRebuildProofs FlambdaMapProofs
  FlambdaReaperFlowProofs
  FlambdaReaperLeastProofs FlambdaReaperCallingConventionsProofs
  FlambdaReaperScheduleProofs FlambdaReaperWrapperShapeProofs
  FlambdaReaperWrapperAutoProofs FlambdaReaperWrapperUnknownProofs
  FlambdaReaperWrapperDerivedProofs FlambdaReaperWrapperScheduleProofs
  FlambdaReaperNeverReturnsScheduleProofs
  FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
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
End SC.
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
  Abbreviation ro_any_source := ro_any_source (only parsing).
  Abbreviation ro_zero_alloc := ro_zero_alloc (only parsing).
  Abbreviation ro_if_used := ro_if_used (only parsing).
  Abbreviation ro_use := ro_use (only parsing).
  Abbreviation only_read_into_read_only := only_read_into_read_only
    (only parsing).
  Abbreviation traverse_widgets_read_only := traverse_widgets_read_only
    (only parsing).
  Abbreviation into_nodes := AutoWidgets.into_nodes (only parsing).
End LP.
Module WA.
  Import FlambdaReaperWrapperAutoProofs.
  Abbreviation alias_in := alias_in (only parsing).
  Abbreviation propagate_in := propagate_in (only parsing).
  Abbreviation if_any_source_in := if_any_source_in (only parsing).
  Abbreviation accessor_in := accessor_in (only parsing).
  Abbreviation constructor_in := constructor_in (only parsing).
  Abbreviation parameter_in := parameter_in (only parsing).
  Abbreviation any_source_of := any_source_of (only parsing).
  Abbreviation derive_dominated_checked := derive_dominated_checked
    (only parsing).
End WA.
Module UA.
  Import FlambdaReaperWrapperUnknownProofs.
  Abbreviation uwit := UnknownArity.uwit (only parsing).
  Abbreviation wit_fact := UnknownArity.wit_fact (only parsing).
  Abbreviation unit_unknown := UnknownArity.unit_unknown (only parsing).
  Abbreviation unknown_read_only := UnknownArity.unknown_read_only
    (only parsing).
  Abbreviation unknown_not_local := unknown_not_local (only parsing).
  Abbreviation constructor_of := constructor_of (only parsing).
End UA.
Module WSh.
  Import FlambdaReaperWrapperShapeProofs.
  Abbreviation traverse_argument_reads := traverse_argument_reads
    (only parsing).
End WSh.
Module WD.
  Import FlambdaReaperWrapperDerivedProofs.
  Abbreviation derive_to_unbox_fixed_checked :=
    derive_to_unbox_fixed_checked (only parsing).
  Abbreviation wrapper_fails_pos := wrapper_fails_pos (only parsing).
End WD.
Module NRS.
  Import FlambdaReaperNeverReturnsScheduleProofs.
  Abbreviation schedule_known_witnesses := schedule_known_witnesses
    (only parsing).
End NRS.
Module CSP.
  Import FlambdaReaperUnboxingRefinesClosuresScheduleProofs.
  Abbreviation schedule_used_code_ids := schedule_used_code_ids
    (only parsing).
End CSP.
Module WSP.
  Import FlambdaReaperWrapperScheduleProofs.
  Abbreviation schedule_arm_needs_no_source := schedule_arm_needs_no_source
    (only parsing).
  Abbreviation schedule_arm_needs_no_source_auto :=
    schedule_arm_needs_no_source_auto (only parsing).
  Abbreviation schedule_indirect_arm_needs_no_source :=
    schedule_indirect_arm_needs_no_source (only parsing).
  Abbreviation schedule_kept_result_never_unboxed :=
    schedule_kept_result_never_unboxed (only parsing).
  Abbreviation schedule_fix_arm_never_returns :=
    schedule_fix_arm_never_returns (only parsing).
  Abbreviation schedule_indirect_fix_arm_never_returns :=
    schedule_indirect_fix_arm_never_returns (only parsing).
  Abbreviation decision_at_unbox := decision_at_unbox (only parsing).
  Abbreviation arm_chain_unit := arm_chain_unit (only parsing).
End WSP.

Abbreviation unknown := (Field_call_witness Unknown_arity_code_pointer).

Ltac unfold_rels :=
  cbn [graph_of_facts solution_of_tables holds g_alias g_use g_accessor
       g_constructor g_argument g_parameter g_propagate
       g_alias_if_any_source g_any_usage g_any_source g_any_source_if_used
       g_zero_alloc_source s_alias s_any_usage s_any_source s_has_usage
       s_has_source s_usages s_sources s_reading_field s_escaping_field
       s_field_used] in *.

(* A premise of a rule, in the context. *)
Ltac prem := unfold_rels; first [ reflexivity | eassumption ].

(* ======================================================================== *)
(* [check_unknown_widgets]                                                  *)
(* ======================================================================== *)

Section Widgets.

Variable is_local : field -> bool.
Variable F : facts.
(* The node that the widgets are read off. *)
Variable n : node.
Hypothesis Hunknown : is_local unknown = false.

(* [a] is read off [n] with the field of unknown arity, and gets a source
   from that read only or from aliases that hold where [n] has any
   source. *)
Definition uwidget_of (a : node) : Prop :=
  LP.read_only F a unknown n true ∧ (a, unknown, n) ∈ f_accessor F.

(* What two widgets have of a stage, the one of the other. *)
Definition uwinv (U : tables) : Prop :=
  ∀ a a' : node,
    uwidget_of a -> uwidget_of a' ->
    (∀ from : node,
       mem_pair a from (t_alias U) = true ->
       mem_pair a' from (t_alias U) = true
       ∨ mem_node a' (t_any_source U) = true)
    ∧ (mem_node a (t_any_source U) = true ->
       mem_node a' (t_any_source U) = true)
    ∧ (∀ y : node,
         mem_pair a y (t_sources U) = true ->
         mem_pair a' y (t_sources U) = true).

(* A step concludes of a widget what it concludes of the other: the
   rules read the same tuples and the same guards. *)
Lemma uwinv_reached (U : tables) : reached is_local F U -> uwinv U.
Proof.
  induction 1 as [ | first second U U' HU IH Hn].
  - intros a a' _ _. cbn.
    split; [ | split ]; intros; discriminate.
  - intros a a' [Ra Aa] [Ra' Aa'].
    destruct (IH a a' (conj Ra Aa) (conj Ra' Aa')) as (IA & IB & ID).
    destruct (IH a' a (conj Ra' Aa') (conj Ra Aa)) as (_ & IB' & _).
    pose proof (fun b => SC.next_stage_incl _ _ _ _ _ _ b Hn) as Hup.
    pose proof (fun b => SC.next_stage_concludes _ _ _ _ _ _ b Hn) as Hcn.
    cbv beta in Hup, Hcn.
    assert (HA : ∀ from : node,
               mem_pair a from (t_alias U') = true ->
               mem_pair a' from (t_alias U') = true
               ∨ mem_node a' (t_any_source U') = true).
    { intros from Hal.
      apply (proj1 (Hn (Atom_alias a from))) in Hal as [Hal | Hc].
      - destruct (IA from Hal) as [H | H];
          [ left; exact (Hup (Atom_alias a' from) H)
          | right; exact (Hup (Atom_any_source a') H) ].
      - inversion Hc; subst; unfold_rels.
        + exfalso. eapply (LP.ro_alias _ _ _ _ _ Ra). eassumption.
        + exfalso. eapply (LP.ro_propagate _ _ _ _ _ Ra). eassumption.
        + match goal with
          | H : (_, a, _) ∈ f_alias_if_any_source F |- _ =>
              destruct (LP.ro_if_any_source _ _ _ _ _ Ra _ _ H) as [_ ->]
          end.
          right. apply (Hcn (Atom_any_source a')).
          eapply cn_any_source_accessor; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          left. apply (Hcn (Atom_alias a' from)).
          eapply cn_alias_constructor_usage; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          congruence.
        + exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Ra). eassumption.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          left. apply (Hcn (Atom_alias a' from)).
          eapply cn_alias_accessor_source; prem.
        + match goal with
          | H : (a, _, _) ∈ f_accessor F |- _ =>
              destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
          end.
          congruence.
        + match goal with
          | H : mem_field_node ?r a (t_reading_field U) = true |- _ =>
              destruct (SC.reached_reading_field _ _ _ _ _ HU H)
                as (b & Hb & Hl)
          end.
          destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ Hb) as [-> ->].
          congruence.
        + exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Ra). eassumption. }
    assert (HB : mem_node a (t_any_source U') = true ->
                 mem_node a' (t_any_source U') = true).
    { intros Has.
      apply (proj1 (Hn (Atom_any_source a))) in Has as [Has | Hc];
        [ exact (Hup (Atom_any_source a') (IB Has)) | ].
      inversion Hc; subst; unfold_rels.
      - exfalso. eapply (LP.ro_any_source _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (LP.ro_zero_alloc _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (LP.ro_if_used _ _ _ _ _ Ra). eassumption.
      - match goal with
        | H : mem_pair a ?from (t_alias U) = true,
          H' : mem_node ?from (t_any_source U) = true |- _ =>
            destruct (IA from H) as [Hal' | Has'];
            [ apply (Hcn (Atom_any_source a'));
              eapply cn_any_source_alias; prem
            | exact (Hup (Atom_any_source a') Has') ]
        end.
      - exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Ra). eassumption.
      - match goal with
        | H : (a, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Ra _ _ H) as [-> ->]
        end.
        apply (Hcn (Atom_any_source a')).
        eapply cn_any_source_accessor; prem.
      - exfalso. eapply (LP.ro_use _ _ _ _ _ Ra). eassumption. }
    assert (HD : ∀ y : node,
               mem_pair a y (t_sources U') = true ->
               mem_pair a' y (t_sources U') = true).
    { intros y Hs.
      apply (proj1 (Hn (Atom_sources a y))) in Hs as [Hs | Hc];
        [ exact (Hup (Atom_sources a' y) (ID y Hs)) | ].
      inversion Hc; subst; unfold_rels.
      - exfalso. eapply (LP.ro_constructor _ _ _ _ _ Ra). eassumption.
      - exfalso. eapply (LP.ro_parameter_base _ _ _ _ _ Ra). eassumption.
      - assert (Hna' : mem_node a' (t_any_source U) = false).
        { apply Bool.not_true_iff_false. intros Hx. apply IB' in Hx.
          congruence. }
        match goal with
        | H : mem_pair a ?from (t_alias U) = true |- _ =>
            destruct (IA from H) as [Hal' | Has'];
            [ | rewrite Has' in Hna'; discriminate Hna' ]
        end.
        apply (Hcn (Atom_sources a' y)).
        eapply cn_sources_alias; prem. }
    split; [ exact HA | split; [ exact HB | exact HD ] ].
Qed.

End Widgets.

Theorem schedule_traverse_unknown_widgets :
  schedule_traverse_unknown_widgets_statement.
Proof.
  intros flag is_local u e T Hslots [Hreach _].
  pose proof (UA.unknown_not_local is_local Hslots) as Hu.
  unfold check_unknown_widgets. apply forallb_forall.
  intros [[a f] n] Hacc. apply forallb_forall.
  intros [[a' f'] n'] Hacc'. cbn beta iota.
  destruct (field_eqb f unknown && field_eqb f' f && node_eqb n' n) eqn:E;
    [ | reflexivity ].
  apply andb_true_iff in E as [E Hn]. apply andb_true_iff in E as [Hf Hf'].
  apply field_eqb_eq in Hf, Hf'. apply node_eqb_eq in Hn. subst.
  pose proof (LP.only_read_into_read_only _ _ _ _ _
                (UA.unknown_read_only flag u e _ _ Hacc)) as Hro.
  pose proof (LP.only_read_into_read_only _ _ _ _ _
                (UA.unknown_read_only flag u e _ _ Hacc')) as Hro'.
  destruct (uwinv_reached is_local _ n Hu T Hreach a a' (conj Hro Hacc)
              (conj Hro' Hacc'))
    as (_ & HB & HD).
  destruct (uwinv_reached is_local _ n Hu T Hreach a' a (conj Hro' Hacc')
              (conj Hro Hacc))
    as (_ & HB' & _).
  cbn [negb orb]. apply andb_true_iff. split.
  - apply Bool.eqb_true_iff. apply Bool.eq_iff_eq_true.
    split; [ exact HB | exact HB' ].
  - apply forallb_forall. intros [x y] Hin. cbn beta iota.
    destruct (node_eqb x a) eqn:Ex; [ | reflexivity ].
    apply node_eqb_eq in Ex. subst x. cbn.
    exact (HD y (proj2 (mem_pair_In _ _ _) Hin)).
Qed.

(* ======================================================================== *)
(* [check_unknown_witnesses]                                                *)
(* ======================================================================== *)

Section Witnesses.

Variable a : acc.
Variable is_local : field -> bool.
Variable T : tables.
Hypothesis Hloc : is_local_slots_only is_local.
Hypothesis Hsched : schedule_solution is_local (facts_of_list (acc_facts a)) T.
Hypothesis Hwit : ∀ id cd x fct,
  (id, cd) ∈ acc_code_deps a -> x ∈ cd_unknown_arity_call_witnesses cd ->
  fct ∈ acc_facts a ->
  x ∈ LP.into_nodes fct ->
  UA.wit_fact x fct.
Hypothesis Hcid : ∀ id cd x,
  (id, cd) ∈ acc_code_deps a -> x ∈ cd_unknown_arity_call_witnesses cd ->
  Fact_constructor x Field_code_id_of_call_witness (Node_code_id id)
  ∈ acc_facts a.
Hypothesis Hcons : ∀ b from,
  Fact_constructor b unknown from ∈ acc_facts a ->
  UA.uwit a from ∨ Fact_any_source from ∈ acc_facts a.

Abbreviation F := (facts_of_list (acc_facts a)).

Hypothesis Hro : ∀ x n,
  (x, unknown, n) ∈ f_accessor F -> LP.read_only F x unknown n true.

(* A stage with a tuple has every input any source. *)
Lemma inputs_in_u (U : tables) (b : atom) (x : node) :
  reached is_local F U -> holds (solution_of_tables U) b = true ->
  x ∈ f_any_source F -> mem_node x (t_any_source U) = true.
Proof.
  intros HU Hb Hx. destruct HU as [ | f s U0 U HU0 Hn].
  - rewrite SC.holds_empty in Hb. discriminate Hb.
  - apply (SC.next_stage_concludes _ _ _ _ _ _ (Atom_any_source x) Hn).
    apply cn_any_source_input. exact Hx.
Qed.

(* Nothing is aliased into a witness of unknown arity of a code dep. *)
Lemma no_alias_into_witness_s (U : tables) (id : code_id) (cd : code_dep)
    (x from : node) :
  reached is_local F U -> (id, cd) ∈ acc_code_deps a ->
  x ∈ cd_unknown_arity_call_witnesses cd ->
  mem_pair x from (t_alias U) = false.
Proof.
  intros HU Hin Hx.
  destruct (mem_pair x from (t_alias U)) eqn:E; [ exfalso | reflexivity ].
  destruct (SC.reached_support is_local F U HU (Atom_alias x from) E)
    as (f & s & V & HV & _ & Hc).
  pose proof (fun fct => Hwit id cd x fct Hin Hx) as Hk.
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
    | H : (_, _, _) ∈ f_parameter _ |- _ =>
      exact (Hk _ (WA.parameter_in _ _ _ _ H) (or_intror (or_introl eq_refl))
               eq_refl)
    | H : (_, _, _) ∈ f_accessor _ |- _ =>
      exact (Hk _ (WA.accessor_in _ _ _ _ H) (or_introl eq_refl))
    end.
Qed.

(* The one source of a witness of unknown arity of a code dep is
   itself. *)
Lemma witness_sources_s (U : tables) (id : code_id) (cd : code_dep)
    (x s : node) :
  reached is_local F U -> (id, cd) ∈ acc_code_deps a ->
  x ∈ cd_unknown_arity_call_witnesses cd ->
  mem_pair x s (t_sources U) = true -> s = x.
Proof.
  intros HU Hin Hx Hs.
  destruct (SC.reached_support is_local F U HU (Atom_sources x s) Hs)
    as (f & s0 & V & HV & _ & Hc).
  inversion Hc; subst; unfold_rels; try reflexivity.
  match goal with
  | H : mem_pair ?y ?from (t_alias V) = true |- _ =>
    rewrite (no_alias_into_witness_s V id cd y from HV Hin Hx) in H;
    discriminate H
  end.
Qed.

Section Widget.

Variable x n : node.
Hypothesis Hacc : (x, unknown, n) ∈ f_accessor F.
Hypothesis Hrx : LP.read_only F x unknown n true.

(* An alias of a node read off [n] with the field of unknown arity is
   concluded from a constructor of that field, or comes with any source
   of the node. *)
Lemma uwidget_alias_s (U : tables) :
  reached is_local F U ->
  ∀ from : node,
    mem_pair x from (t_alias U) = true ->
    (∃ b : node, (b, unknown, from) ∈ f_constructor F)
    ∨ mem_node x (t_any_source U) = true.
Proof.
  pose proof (UA.unknown_not_local is_local Hloc) as Hunknown.
  induction 1 as [ | f s U U' HU IH Hn]; intros from Hal.
  - cbn in Hal. discriminate Hal.
  - apply (proj1 (Hn (Atom_alias x from))) in Hal as [Hal | Hc].
    + destruct (IH from Hal) as [H | H]; [ left; exact H | right ].
      exact (SC.next_stage_incl _ _ _ _ _ _ (Atom_any_source x) Hn H).
    + inversion Hc; subst; unfold_rels.
      * exfalso. eapply (LP.ro_alias _ _ _ _ _ Hrx). eassumption.
      * exfalso. eapply (LP.ro_propagate _ _ _ _ _ Hrx). eassumption.
      * match goal with
        | H : (_, x, _) ∈ f_alias_if_any_source F |- _ =>
            destruct (LP.ro_if_any_source _ _ _ _ _ Hrx _ _ H) as [_ ->]
        end.
        right.
        apply (SC.next_stage_concludes _ _ _ _ _ _ (Atom_any_source x) Hn).
        eapply cn_any_source_accessor; unfold_rels;
          first [ reflexivity | eassumption ].
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        left. eexists. eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        congruence.
      * exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Hrx). eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        left. eexists. eassumption.
      * match goal with
        | H : (x, _, _) ∈ f_accessor F |- _ =>
            destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ H) as [-> ->]
        end.
        congruence.
      * match goal with
        | H : mem_field_node ?r x (t_reading_field U) = true |- _ =>
            destruct (SC.reached_reading_field _ _ _ _ _ HU H)
              as (b0 & Hb0 & Hl)
        end.
        destruct (LP.ro_accessor _ _ _ _ _ Hrx _ _ Hb0) as [-> ->].
        congruence.
      * exfalso. eapply (LP.ro_parameter_to _ _ _ _ _ Hrx). eassumption.
Qed.

(* A source of [x] is held in the field of unknown arity of a node and is
   a witness of unknown arity of a code dep. *)
Lemma unknown_source_s (s : node) :
  (x, s) ∈ t_sources T ->
  (∃ b, (b, unknown, s) ∈ f_constructor F) ∧ UA.uwit a s.
Proof.
  intros Hs. apply (proj2 (mem_pair_In _ _ _)) in Hs.
  destruct (SC.reached_support is_local F T (proj1 Hsched)
              (Atom_sources x s) Hs)
    as (f & s0 & V & HV & _ & Hc).
  inversion Hc; subst; unfold_rels.
  - exfalso. eapply (LP.ro_constructor _ _ _ _ _ Hrx). eassumption.
  - exfalso. eapply (LP.ro_parameter_base _ _ _ _ _ Hrx). eassumption.
  - match goal with
    | Hal : mem_pair x ?from (t_alias V) = true,
      Hsf : mem_pair ?from s (t_sources V) = true,
      Hgf : mem_node ?from (t_any_source V) = false,
      Hgx : mem_node x (t_any_source V) = false |- _ =>
        destruct (uwidget_alias_s V HV from Hal) as [(b & Hb) | Hax];
        [ | rewrite Hax in Hgx; discriminate Hgx ];
        destruct (Hcons _ _ (WA.constructor_in _ _ _ _ Hb))
          as [(id & cd & Hin & Hfrom) | Hany];
        [ pose proof (witness_sources_s V id cd from s HV Hin Hfrom Hsf)
            as Hsf';
          subst s;
          split; [ exists b; exact Hb | exists id, cd; split; assumption ]
        | rewrite (inputs_in_u V (Atom_sources from s) _ HV Hsf
                     (WA.any_source_of _ _ Hany)) in Hgf;
          discriminate Hgf ]
    end.
Qed.

End Widget.

Lemma unknown_witnesses_s : check_unknown_witnesses F T = true.
Proof.
  unfold check_unknown_witnesses. apply forallb_forall.
  intros [[x f] n] Hacc. cbv beta iota.
  destruct (field_eqb f unknown) eqn:Ef; [ | reflexivity ].
  apply field_eqb_eq in Ef. subst f. cbn [negb orb].
  apply forallb_forall. intros [x' s] Hs. cbv beta iota.
  destruct (node_eqb x' x) eqn:Ex; [ | reflexivity ].
  apply node_eqb_eq in Ex. subst x'.
  destruct (mem_node s (t_has_source T)); [ | reflexivity ].
  cbn [negb orb].
  destruct (unknown_source_s x n Hacc (Hro x n Hacc) s Hs)
    as [(b & Hb) (id & cd & Hin & Hx)].
  apply andb_true_intro. split.
  - apply existsb_exists. exists (b, unknown, s). split; [ exact Hb | ].
    rewrite field_eqb_refl, node_eqb_refl. reflexivity.
  - apply existsb_exists.
    exists (s, Field_code_id_of_call_witness, Node_code_id id).
    split; [ exact (UA.constructor_of _ _ _ _ (Hcid _ _ _ Hin Hx)) | ].
    rewrite field_eqb_refl, node_eqb_refl. reflexivity.
Qed.

End Witnesses.

Theorem schedule_traverse_unknown_witnesses :
  schedule_traverse_unknown_witnesses_statement.
Proof.
  intros flag is_local u e T Hloc Hsched.
  destruct (UA.unit_unknown flag u e) as (_ & Hwit & Hcid & Hcons).
  pose proof (fun x n H =>
                LP.only_read_into_read_only _ _ _ _ _
                  (UA.unknown_read_only flag u e x n H)) as Hro.
  rewrite traverse_unit_acc_facts in Hsched, Hro |- *.
  exact (unknown_witnesses_s _ is_local T Hloc Hsched Hwit Hcid Hcons Hro).
Qed.

(* ======================================================================== *)
(* The statements                                                           *)
(* ======================================================================== *)

Theorem schedule_arm_needs_no_source_traversal :
  schedule_arm_needs_no_source_traversal_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hknown Hcount Hkinds.
  exact (WSP.schedule_arm_needs_no_source flag is_local u e T
           cannot_change max_unbox_size lambda_lifting dominated to_unbox
           Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox Hwidgets
           (CSP.schedule_used_code_ids flag is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads flag u e) Hknown Hcount Hkinds).
Qed.

Theorem schedule_arm_needs_no_source_auto_traversal :
  schedule_arm_needs_no_source_auto_traversal_statement.
Proof.
  intros is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hknown Hcount Hkinds.
  exact (WSP.schedule_arm_needs_no_source_auto is_local u e T
           cannot_change max_unbox_size lambda_lifting dominated to_unbox
           Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox
           (CSP.schedule_used_code_ids Auto is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads Auto u e) Hknown Hcount Hkinds).
Qed.

Theorem schedule_indirect_arm_needs_no_source_traversal :
  schedule_indirect_arm_needs_no_source_traversal_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hknown Huw Hux Hcount Hkinds.
  exact (WSP.schedule_indirect_arm_needs_no_source flag
           is_local u e T cannot_change max_unbox_size lambda_lifting
           dominated to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox
           Hwidgets (CSP.schedule_used_code_ids flag is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads flag u e) Hknown Huw Hux Hcount Hkinds).
Qed.

Theorem schedule_kept_result_never_unboxed_traversal :
  schedule_kept_result_never_unboxed_traversal_statement.
Proof.
  intros flag is_local u e T cannot_change max_unbox_size lambda_lifting
    dominated to_unbox F code_deps unboxed Hloc Hslots Hfrag Hsched Hcc Hdom
    Hunbox Hwidgets Hknown Hcount Hkinds.
  exact (WSP.schedule_kept_result_never_unboxed flag is_local
           u e T cannot_change max_unbox_size lambda_lifting dominated
           to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox Hwidgets
           (CSP.schedule_used_code_ids flag is_local u e T Hloc Hsched)
           (WSh.traverse_argument_reads flag u e) Hknown Hcount Hkinds).
Qed.

Theorem schedule_arm_needs_no_source_auto_end_to_end :
  schedule_arm_needs_no_source_auto_end_to_end_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting to_unbox F code_deps
    cannot_change unboxed Hloc Hslots Hfrag Hsched Hunbox Hcount Hkinds.
  exact (schedule_arm_needs_no_source_auto_traversal
           is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (NRS.schedule_known_witnesses is_local u e T Hloc Hsched) Hcount
           Hkinds).
Qed.

Theorem schedule_kept_result_never_unboxed_auto_end_to_end :
  schedule_kept_result_never_unboxed_auto_end_to_end_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting to_unbox F code_deps
    cannot_change unboxed Hloc Hslots Hfrag Hsched Hunbox Hcount Hkinds.
  exact (schedule_kept_result_never_unboxed_traversal
           Auto is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (SC.schedule_apply_widgets is_local F T Hloc Hsched
              (LP.traverse_widgets_read_only u e))
           (NRS.schedule_known_witnesses is_local u e T Hloc Hsched) Hcount
           Hkinds).
Qed.

Theorem sched_indirect_arm_needs_no_source_auto_end_to_end :
  sched_indirect_arm_needs_no_source_auto_end_to_end_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting to_unbox F code_deps
    cannot_change unboxed Hloc Hslots Hfrag Hsched Hunbox Hcount Hkinds.
  exact (schedule_indirect_arm_needs_no_source_traversal
           Auto is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (SC.schedule_apply_widgets is_local F T Hloc Hsched
              (LP.traverse_widgets_read_only u e))
           (NRS.schedule_known_witnesses is_local u
              e T Hloc Hsched)
           (schedule_traverse_unknown_widgets Auto is_local u e T Hloc Hsched)
           (schedule_traverse_unknown_witnesses Auto is_local u e T Hloc Hsched)
           Hcount Hkinds).
Qed.

Theorem schedule_arm_needs_no_source_auto_derived :
  schedule_arm_needs_no_source_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (schedule_arm_needs_no_source_auto_end_to_end
           is_local u e T max_unbox_size lambda_lifting to_unbox Hloc Hslots
           Hfrag Hsched Hunbox Hcount Hkinds).
Qed.

Theorem schedule_kept_result_never_unboxed_auto_derived :
  schedule_kept_result_never_unboxed_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (schedule_kept_result_never_unboxed_auto_end_to_end
           is_local u e T max_unbox_size lambda_lifting to_unbox Hloc Hslots
           Hfrag Hsched Hunbox Hcount Hkinds).
Qed.

Theorem schedule_indirect_arm_needs_no_source_auto_derived :
  schedule_indirect_arm_needs_no_source_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (sched_indirect_arm_needs_no_source_auto_end_to_end
           is_local u e T max_unbox_size lambda_lifting to_unbox Hloc Hslots
           Hfrag Hsched Hunbox Hcount Hkinds).
Qed.

Theorem schedule_fix_arm_never_returns_auto_derived :
  schedule_fix_arm_never_returns_auto_derived_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds ads
    ap Hin Hkind Har Hfails.
  destruct (WD.wrapper_fails_pos ads _ Hfails)
    as (i & fields & fd & Hads & Hfd & Harm).
  rewrite nth_error_map in Hfd.
  destruct (nth_error
              (unit_callee_decisions F T cannot_change code_deps unboxed e ap)
              i)
    as [[fd' kind] | ] eqn:E; [ | discriminate ].
  cbn in Hfd. injection Hfd as ->.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  pose proof (proj1 (FlambdaReaperCallingConventionsProofs
                       .derive_cannot_change_least F T)) as Hcc.
  pose proof (WA.derive_dominated_checked T)
    as Hdom.
  pose proof (SC.schedule_apply_widgets is_local F T Hloc Hsched
                (LP.traverse_widgets_read_only u e))
    as Hwid.
  pose proof (CSP.schedule_used_code_ids Auto
                is_local u e T Hloc Hsched) as Hcodes.
  pose proof (WSh.traverse_argument_reads Auto u
                e) as Hargs.
  pose proof (NRS.schedule_known_witnesses is_local
                u e T Hloc Hsched) as Hknown.
  destruct (ap_call_kind ap) eqn:Hk.
  1, 3:
    refine (WSP.schedule_fix_arm_never_returns Auto is_local u e
              T cannot_change max_unbox_size lambda_lifting (derive_dominated T)
              to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom Hunbox Hwid Hcodes
              Hargs Hknown Hcount Hkinds ads ap i fields fd kind Hin _ Har E
              Hads Harm);
    intros Hc; rewrite Hk in Hc; discriminate Hc.
  destruct Hkind as [H | Hlen]; [ exfalso; exact (H eq_refl) | ].
  exact (WSP.schedule_indirect_fix_arm_never_returns Auto
           is_local u e T cannot_change max_unbox_size lambda_lifting
           (derive_dominated T) to_unbox Hloc Hslots Hfrag Hsched Hcc Hdom
           Hunbox Hwid Hcodes Hargs Hknown
           (schedule_traverse_unknown_widgets Auto
              is_local u e T Hloc Hsched)
           (schedule_traverse_unknown_witnesses Auto
              is_local u e T Hloc Hsched)
           Hcount Hkinds ads ap i fields fd kind Hin Hk Hlen E Hads Harm).
Qed.

Theorem schedule_fix_arm_never_returns_auto_derived_full :
  schedule_fix_arm_never_returns_auto_derived_full_statement.
Proof.
  intros is_local u e T max_unbox_size lambda_lifting F code_deps
    cannot_change to_unbox unboxed Hloc Hslots Hfrag Hsched Hcount Hkinds ads
    ap Hin Hnil Har Hfails.
  destruct (ap_call_kind ap) eqn:Hk.
  1, 3:
    refine (schedule_fix_arm_never_returns_auto_derived is_local u e T
              max_unbox_size
              lambda_lifting Hloc Hslots Hfrag Hsched Hcount Hkinds ads ap Hin
              _ Har Hfails);
    left; rewrite Hk; discriminate.
  pose proof (Hnil eq_refl) as Hne.
  destruct (WD.wrapper_fails_pos ads _ Hfails)
    as (i & fields & fd & Hads & Hfd & Harm).
  rewrite nth_error_map in Hfd.
  destruct (nth_error
              (unit_callee_decisions F T cannot_change code_deps unboxed e ap)
              i)
    as [[fd' kind] | ] eqn:E; [ | discriminate ].
  cbn in Hfd. injection Hfd as ->.
  rewrite <- (WSP.decision_at_unbox ads i fields kind
                Hads)
    in Harm.
  assert (Hunbox :
            check_to_unbox_fixed is_local F T cannot_change max_unbox_size
              lambda_lifting to_unbox
            = true)
    by (unfold to_unbox; apply WD.derive_to_unbox_fixed_checked).
  exact (WSP.arm_chain_unit Auto is_local u e T
           cannot_change max_unbox_size lambda_lifting (derive_dominated T)
           to_unbox Hloc Hslots Hfrag Hsched
           (proj1 (FlambdaReaperCallingConventionsProofs
                     .derive_cannot_change_least F T))
           (WA.derive_dominated_checked T) Hunbox
           (CSP.schedule_used_code_ids Auto
              is_local u e T Hloc Hsched)
           Hcount Hkinds ads ap Hin
           (schedule_traverse_unknown_witnesses Auto
              is_local u e T Hloc Hsched)
           i fd kind Hk Hne E Harm).
Qed.

(* ======================================================================== *)
(* The check of code that never returns                                     *)
(* ======================================================================== *)

(* The rebuilt body of used code with a result of no source has its return
   continuation free nowhere: an [Apply_cont] to it is [Invalid], a call
   returning to it never returns, and the rest of the rebuild keeps the
   free continuations of its parts. *)
Module CheckNeverReturnsS.

Abbreviation fc := free_continuations_of_expr.

Lemma fc_fold_left {A : Type} (f : expr -> A -> expr) (l : list A) :
  (∀ b a, fc (f b a) = fc b) -> ∀ b : expr, fc (List.fold_left f l b) = fc b.
Proof.
  intros Hf. induction l as [ | a l IH]; intros b; [ reflexivity | ].
  cbn [List.fold_left]. rewrite IH. apply Hf.
Qed.

Lemma fold_none {A : Type} (g : option expr -> A -> option expr)
    (l : list A) :
  (∀ a, g None a = None) -> List.fold_left g l None = None.
Proof.
  intros Hg. induction l as [ | a l IH]; [ reflexivity | ].
  cbn [List.fold_left]. rewrite Hg. exact IH.
Qed.

Lemma fc_fold_opt {A : Type} (g : option expr -> A -> option expr)
    (l : list A) :
  (∀ a, g None a = None) ->
  (∀ b a b', g (Some b) a = Some b' -> fc b' = fc b) ->
  ∀ b b' : expr, List.fold_left g l (Some b) = Some b' -> fc b' = fc b.
Proof.
  intros Hn Hs. induction l as [ | a l IH]; intros b b' H.
  - cbn in H. injection H as ->. reflexivity.
  - cbn [List.fold_left] in H. destruct (g (Some b) a) as [b1 | ] eqn:E.
    + rewrite (IH b1 b' H). exact (Hs b a b1 E).
    + rewrite (fold_none g l Hn) in H. discriminate.
Qed.

Section Lets.

Variable sol : solution.
Variable unboxed : list (node * unboxed_fields).
Variable changed : list (node * closure_repr).

Lemma fc_bind_fields (u u' : unboxed_field) (body b : expr) :
  bind_fields u u' body = Some b -> fc b = fc body.
Proof.
  unfold bind_fields. destruct (unboxed_field_pairs Value u u');
    [ | discriminate ].
  intros [= <-]. apply fc_fold_left. intros b0 [[x x'] kind]. reflexivity.
Qed.

Lemma fc_bind_simple (u : unboxed_field) (kind : flambda_kind) (s : simple)
    (body b : expr) :
  bind_field_to_simple u kind s body = Some b -> fc b = fc body.
Proof.
  unfold bind_field_to_simple. destruct u; [ intros [= <-]; reflexivity | ].
  discriminate.
Qed.

Lemma fc_unboxed_binding (en : rebuild_env) (tb : unboxed_fields)
    (d : named) (body : expr) :
  incl (fc (rebuild_unboxed_binding unboxed changed en tb d body)) (fc body).
Proof.
  assert (H : ∀ o, (∀ b, o = Some b -> fc b = fc body) ->
            incl (fc (match o with Some e => e | None => Invalid end))
              (fc body)).
  { intros [b | ] Hb; [ rewrite (Hb b eq_refl); apply incl_refl | ].
    intros k []. }
  unfold rebuild_unboxed_binding. apply H. intros b Hb.
  assert (Hblock : ∀ en tag args b,
            bind_block_fields unboxed en tag args tb body = Some b ->
            fc b = fc body).
  { intros en' tag args b'. unfold bind_block_fields.
    apply fc_fold_opt; [ intros [f u]; reflexivity | ].
    intros b0 [f u] b1 E. destruct f; try discriminate;
      try (exact (fc_bind_simple _ _ _ _ _ E)).
    destruct (unboxed_of unboxed _);
      [ exact (fc_bind_fields _ _ _ _ E)
      | exact (fc_bind_simple _ _ _ _ _ E) ]. }
  assert (Hload : ∀ f arg b,
            load_unboxed_field unboxed changed f arg tb body = Some b ->
            fc b = fc body).
  { intros f arg b'. unfold load_unboxed_field.
    destruct (unboxed_of unboxed arg).
    - destruct (Keyed.lookup _ _ _); [ apply fc_bind_fields | discriminate ].
    - destruct (changed_of changed arg) as [repr | ]; [ | discriminate ].
      destruct f; try discriminate.
      destruct (Keyed.lookup _ _ _) as [u | ]; [ | discriminate ].
      destruct (unboxed_field_pairs _ _ _); [ | discriminate ].
      intros [= <-]. apply fc_fold_left. intros b0 [[x slot] kind].
      reflexivity. }
  assert (Hbox : ∀ bn contents b,
            bind_boxed_number_field bn contents tb body = Some b ->
            fc b = fc body).
  { intros bn contents b'. unfold bind_boxed_number_field.
    apply fc_fold_opt; [ intros [f u]; reflexivity | ].
    intros b0 [f u] b1 E. destruct f; try discriminate.
    destruct (Nat.eqb _ _); [ exact (fc_bind_simple _ _ _ _ _ E) | ].
    discriminate. }
  repeat match type of Hb with
  | context [match ?x with _ => _ end] => destruct x
  end;
  first [ discriminate | injection Hb as <-; reflexivity
        | exact (Hload _ _ _ Hb) | exact (Hblock _ _ _ _ Hb)
        | exact (Hbox _ _ _ Hb) | exact (fc_bind_fields _ _ _ _ Hb) ].
Qed.

Lemma fc_let_u (en : rebuild_env) (x : variable) (kind : flambda_kind)
    (d : named) (body : expr) :
  incl (fc (rebuild_let_u sol unboxed changed en x kind d body)) (fc body).
Proof.
  unfold rebuild_let_u.
  repeat match goal with
  | |- context [match ?x with _ => _ end] => destruct x
  end;
  first [ apply incl_refl | intros k [] ].
Qed.

Lemma fc_changed_binding (en : rebuild_env) (repr : closure_repr)
    (x : variable) (kind : flambda_kind) (d : named) (body : expr) :
  incl (fc (rebuild_changed_binding sol unboxed changed en repr x kind d
              body))
    (fc body).
Proof.
  unfold rebuild_changed_binding.
  destruct d; try apply fc_let_u. apply incl_refl.
Qed.

Lemma fc_unboxed_set (bound : list variable)
    (vs : list (value_slot * simple)) (body : expr) :
  incl (fc (rebuild_unboxed_set sol unboxed bound vs body)) (fc body).
Proof.
  unfold rebuild_unboxed_set.
  destruct (List.fold_left _ bound (Some body)) as [b | ] eqn:E;
    [ | intros k [] ].
  enough (Hb : fc b = fc body) by (rewrite Hb; apply incl_refl).
  revert E. apply fc_fold_opt.
  - intros x. reflexivity.
  - intros b0 x b1 E1.
    destruct (is_var_used sol x Value);
      [ | injection E1 as <-; reflexivity ].
    destruct (unboxed_of_node unboxed (Node_variable x)) as [tb | ];
      [ | discriminate ].
    unfold bind_closure_fields in E1. revert E1.
    apply fc_fold_opt; [ intros [f u]; reflexivity | ].
    intros b2 [f u] b3 E2. destruct f; try discriminate.
    destruct (lookup _ vs) as [arg | ]; [ | discriminate ].
    destruct (unboxed_of unboxed arg);
      [ exact (fc_bind_fields _ _ _ _ E2)
      | exact (fc_bind_simple _ _ _ _ _ E2) ].
Qed.

End Lets.

Lemma in_without_inv (a : positive) (bound names : list positive) :
  a ∈ without bound names -> a ∈ names ∧ a ∉ bound.
Proof.
  unfold without. rewrite filter_In, negb_true_iff. intros [Hin Hb].
  split; [ exact Hin | ]. intros Ha.
  apply FlambdaMapProofs.among_In in Ha. congruence.
Qed.

Lemma fc_wrapper (ff : positive) (en : unbox_env) (ap : apply_expr)
    (fds : list (decision * flambda_kind)) (nr : bool) (k : continuation) :
  k ∈ fc (make_apply_wrapper_u true ff None [] en ap fds nr) ->
  k = ap_exn_continuation ap ∨ (k = ap_continuation ap ∧ nr = false).
Proof.
  unfold make_apply_wrapper_u. cbn [andb].
  destruct nr;
    [ | destruct (wrapper_args_u _ _ _) as [args | ];
        [ destruct (args_are_params _ _) | ] ];
    cbn [free_continuations_of_expr free_continuations_of_handler
         apply_cont_continuations ac_continuation ac_trap_action
         with_continuation ap_continuation ap_exn_continuation];
    intros H;
    repeat match goal with
    | H : _ ∈ _ ++ _ |- _ => apply in_app_or in H as [H | H]
    | H : _ ∈ without _ _ |- _ =>
      apply in_without_inv in H as [H H']
    | H : _ ∈ [] |- _ => destruct H
    | H : _ ∈ _ :: _ |- _ => destruct H as [H | H]
    | H : _ ∈ apply_cont_continuations _ |- _ =>
      unfold apply_cont_continuations in H;
      cbn [ac_continuation ac_trap_action] in H
    end;
    subst;
    first [ left; reflexivity | right; split; reflexivity
          | exfalso; apply H'; left; reflexivity ].
Qed.

Section Rebuilt.

Variable F : facts.
Variable sol : solution.
Variable cc : node -> bool.
Variable cds : finite_map code_dep.
Variable pdc : bool.
Variable uci : list code_id.
Variable codes : finite_map code_metadata.
Variable unboxed : list (node * unboxed_fields).
Variable ff : positive.
Variable changed : list (node * closure_repr).

Lemma fc_apply (en : unbox_env) (ap : apply_expr) (k : continuation) :
  k ∈ fc (rebuild_apply_u true F sol cc cds pdc uci codes unboxed ff None en
    ap) ->
  k = ap_exn_continuation ap
  ∨ (k = ap_continuation ap ∧ apply_never_returns F sol cds codes ap = false).
Proof.
  unfold rebuild_apply_u. intros H.
  repeat match type of H with
  | context [match ?x with _ => _ end] => destruct x
  end;
  first [ destruct H
        | apply fc_wrapper in H; cbn [ap_continuation ap_exn_continuation] in H;
          exact H ].
Qed.

Lemma fc_apply_cont (en : unbox_env) (ac : apply_cont) (k : continuation) :
  k ∈ fc (rebuild_apply_cont_u sol unboxed en ac) ->
  k ∈ apply_cont_continuations ac
  ∧ (k = ac_continuation ac ->
     existsb (simple_has_no_source sol) (ac_args ac) = false).
Proof.
  unfold rebuild_apply_cont_u, rewrite_apply_cont_u.
  destruct (existsb _ _) eqn:E; [ intros [] | ].
  intros H.
  split; [ | intros _; reflexivity ].
  assert (Hg : ∀ o : option (list simple),
             k ∈ fc (match
                       match o with
                       | Some args =>
                         Some {| ac_continuation := ac_continuation ac;
                                 ac_args := args;
                                 ac_trap_action := ac_trap_action ac |}
                       | None => None
                       end
                     with
                     | Some ac => Apply_cont ac
                     | None => Invalid
                     end) ->
             k ∈ apply_cont_continuations ac).
  { intros [args | ] H0; [ exact H0 | destruct H0 ]. }
  exact (Hg _ H).
Qed.

Lemma fc_switch (en : unbox_env) (scrutinee : simple)
    (arms : list (Z * apply_cont)) (k : continuation) :
  k ∈ fc (rebuild_switch_u sol unboxed en scrutinee arms) ->
  ∃ d ac, (d, ac) ∈ Keyed.compact Z.eqb arms
    ∧ k ∈ apply_cont_continuations ac
    ∧ (k = ac_continuation ac ->
       existsb (simple_has_no_source sol) (ac_args ac) = false).
Proof.
  unfold rebuild_switch_u.
  destruct (Keyed.is_empty _); [ intros [] | ].
  cbn [free_continuations_of_expr]. intros H.
  apply in_flat_map in H as ([d ac'] & Hin & H). cbn [snd] in H.
  apply in_flat_map in Hin as ([d' ac] & Hin & Hd).
  destruct (rewrite_apply_cont_u sol unboxed en ac) as [ac0 | ] eqn:E;
    [ | destruct Hd ].
  destruct Hd as [[= <- <-] | []].
  exists d', ac. split; [ exact Hin | ].
  assert (Hr : k ∈ fc (rebuild_apply_cont_u sol unboxed en ac)).
  { unfold rebuild_apply_cont_u. rewrite E. exact H. }
  exact (fc_apply_cont en ac k Hr).
Qed.

End Rebuilt.

Lemma combine_nth_some {A B : Type} (l : list A) (l' : list B) (i : nat)
    (a : A) (b : B) :
  nth_error l i = Some a -> nth_error l' i = Some b ->
  nth_error (combine l l') i = Some (a, b).
Proof.
  revert l' i. induction l as [ | x l IH]; intros [ | y l'] [ | i]; cbn;
    try discriminate; auto.
  intros [= ->] [= ->]. reflexivity.
Qed.

Lemma call_groups_length (ap : apply_expr) :
  ap_args_arity ap <> [] ->
  length (FlambdaReaperFlowProofs.call_groups ap) = length (ap_args_arity ap).
Proof.
  intros H. unfold FlambdaReaperFlowProofs.call_groups, group_by_parameter.
  pose proof (FlambdaReaperWrapperScheduleProofs.group_by_sizes_length
                (map (@length flambda_kind)
                   (unarize_per_parameter (ap_args_arity ap)))
                (ap_args ap)) as E.
  rewrite length_map in E. unfold unarize_per_parameter in E.
  rewrite length_map in E.
  destruct (group_by_sizes _ _) as [ | g gs]; cbn [at_least_one_group];
    [ | exact E ].
  cbn in E. destruct (ap_args_arity ap); [ congruence | discriminate ].
Qed.

Section Flow.

Variable is_local : field -> bool.
Variable u : unit_interface.
Variable e0 : expr.
Variable T : tables.

Abbreviation F := (traverse_unit Auto u e0).
Abbreviation G := (graph_of_facts F).
Abbreviation S := (solution_of_tables T).
Abbreviation cds := (unit_code_deps Auto u e0).

Hypothesis Hloc : is_local_slots_only is_local.
Hypothesis Hsched : schedule_solution is_local F T.
Variable slots_read : Prop.
Variable noted : symbol -> Prop.
Variable deps : closure_dep -> Prop.
Hypothesis Hconsts : g_any_source G Node_all_constants.
Hypothesis Hnodup : NoDup (map fst cds).
Hypothesis Hids :
  ∀ id, id ∈ map fst cds -> id ∈ static_names code_ids_of_binding e0.

Abbreviation code_edges :=
  (FlambdaReaperFlowProofs.code_edges G noted deps cds (unit_kept e0)
     (unit_codes e0) (static_names symbols_of_binding e0) slots_read False).

Hypothesis Hcode_edges : ∀ id c, (id, c) ∈ unit_codes e0 -> code_edges id c.

Lemma closedU : closed is_local G S.
Proof. exact (FlambdaReaperWrapperScheduleProofs.closedS is_local F T Hsched).
  Qed.

Lemma ret_nl (rk : return_kind) : is_local (Field_return_of_call rk) = false.
Proof.
  exact (FlambdaReaperWrapperScheduleProofs.return_not_local is_local rk Hloc).
Qed.

Lemma wit_nl (ep : closure_entry_point) :
  is_local (Field_call_witness ep) = false.
Proof.
  exact (FlambdaReaperWrapperScheduleProofs.witness_not_local is_local Hloc ep).
Qed.

(* An argument of an [Apply_cont] to a continuation one of whose
   parameters has no source has none. *)
Lemma ac_no_source (ce : finite_map (list node)) (ac : apply_cont)
    (ns : list node) (r : node) :
  FlambdaReaperFlowProofs.apply_cont_edges G noted ce ac ->
  count_ok (FlambdaReaperFlowProofs.counts ce) (ac_continuation ac)
    (length (ac_args ac))
  = true ->
  lookup (ac_continuation ac) ce = Some ns -> r ∈ ns ->
  s_has_source S r = false ->
  existsb (simple_has_no_source S) (ac_args ac) = true.
Proof.
  intros [Hal _] Hc Hk Hr Hno.
  unfold count_ok in Hc.
  rewrite FlambdaReaperWrapperScheduleProofs.lookup_counts, Hk in Hc.
  cbn [option_map] in Hc. apply Nat.eqb_eq in Hc.
  apply In_nth_error in Hr as [i Hi].
  destruct (nth_error (ac_args ac) i) as [s | ] eqn:Hs.
  2:{ apply nth_error_None in Hs.
      assert (i < length ns) by (apply nth_error_Some; congruence). lia. }
  assert (Hin : (r, s) ∈ combine ns (ac_args ac)).
  { apply (nth_error_In _ i). exact (combine_nth_some _ _ i r s Hi Hs). }
  pose proof (Hal ns Hk r s Hin) as Ha.
  apply existsb_exists. exists s. split; [ exact (nth_error_In _ _ Hs) | ].
  assert (Hs0 : s_has_source S (node_of_simple s) = false).
  { destruct (s_has_source S (node_of_simple s)) eqn:E; [ | reflexivity ].
    rewrite (has_source_alias _ _ _ closedU _ _ E
               (alias_input _ _ _ closedU _ _ Ha)) in Hno.
    discriminate. }
  destruct s as [x | sym | c]; cbn [simple_has_no_source node_of_simple] in *;
    try (rewrite Hs0; reflexivity).
  rewrite (has_source_any _ _ _ closedU _
             (any_source_input _ _ _ closedU _ Hconsts)) in Hs0.
  discriminate.
Qed.

(* The witnesses of a call of unknown arity whose result of rank [i] has no
   source have no source of any source. *)
Lemma chain_no_any (returns : list node) (exn called : node) (i : nat)
    (r : node) :
  nth_error returns i = Some r -> s_has_source S r = false ->
  ∀ l first w,
    FlambdaReaperFlowProofs.caller_chain_edges G returns exn called
      ((first, w) :: l) ->
    s_any_source S w = false.
Proof.
  intros Hi Hno l. induction l as [ | [f' w'] l IH]; intros first w Hch.
  - destruct Hch as (_ & _ & _ & Hres & _).
    destruct (s_any_source S w) eqn:E; [ | reflexivity ].
    pose proof (any_source_accessor _ _ _ closedU w _ r E (Hres i r Hi)
                  (ret_nl _)) as Hr.
    rewrite (has_source_any _ _ _ closedU r Hr) in Hno. discriminate.
  - destruct Hch as (_ & _ & _ & (v & Hv & Hw') & Hrest).
    pose proof (IH f' w' Hrest) as Hw'0.
    destruct (s_any_source S w) eqn:E; [ | reflexivity ].
    pose proof (any_source_accessor _ _ _ closedU w _ v E Hv (ret_nl _))
      as Hav.
    rewrite (any_source_accessor _ _ _ closedU v _ w' Hav Hw' (wit_nl _))
      in Hw'0.
    discriminate.
Qed.

Definition approx (cs : allocation_sources) (base : node) : Prop :=
  match cs with
  | Any_source => s_any_source S base = true
  | Sources m => ∀ x, m x = true -> s_sources S base x = true
  end.

(* What [never_returns_of_call] reads along the chain of witnesses of a
   call of unknown arity is among the sources of those witnesses: a
   result of rank [i] with no source makes it [true]. *)
Lemma chain_never_returns (returns : list node) (exn called : node)
    (i : nat) (r : node) (nres : nat) :
  nth_error returns i = Some r -> s_has_source S r = false -> i < nres ->
  ∀ l first w (num : list nat) (n : nat) cs base a,
    FlambdaReaperFlowProofs.caller_chain_edges G returns exn called
      ((first, w) :: l) ->
    length num = length l ->
    approx cs base ->
    g_accessor G a (Field_call_witness Unknown_arity_code_pointer) base ->
    (s_any_source S a = true -> s_any_source S w = true) ->
    (∀ s, s_sources S a s = true -> s_any_source S w = false ->
          s_sources S w s = true) ->
    never_returns_of_call F S Unknown_arity_code_pointer cs (n :: num) nres
    = true.
Proof.
  intros Hi Hno Hlt l.
  induction l as [ | [f' w'] l IH];
    intros first w num n cs base a Hch Hlen Happ Ha Hany Hsrc;
    pose proof (chain_no_any returns exn called i r Hi Hno _ first w Hch)
      as Hw;
    (assert (Hasa : s_any_source S a = false)
       by (destruct (s_any_source S a); [ | reflexivity ];
           rewrite (Hany eq_refl) in Hw; discriminate));
    (assert (Hasb : s_any_source S base = false)
       by (destruct (s_any_source S base) eqn:E; [ | reflexivity ];
           rewrite (any_source_accessor _ _ _ closedU base _ a E Ha
                      (wit_nl _)) in Hasa;
           discriminate));
    (destruct cs as [ | m]; [ cbn [approx] in Happ; congruence | ]);
    cbn [never_returns_of_call]; unfold get_field_sources;
    (match goal with
     | |- context [if existsb ?p (f_constructor F) then _ else _] =>
       destruct (existsb p (f_constructor F)) eqn:Eany
     end;
     [ exfalso; apply existsb_exists in Eany as ([[x f] y] & Hc & Ht);
       cbn beta iota in Ht;
       apply andb_true_iff in Ht as [Ht Hy];
       apply andb_true_iff in Ht as [Hx Hf];
       apply field_eqb_eq in Hf; subst f;
       pose proof (alias_accessor_source _ _ _ closedU base x _ a y Ha
                     (Happ x Hx) Hasb Hc) as Hay;
       rewrite (any_source_alias _ _ _ closedU y a Hay Hy) in Hasa;
       discriminate | ]);
    cbn beta iota;
    (* The sources read are those of [w]. *)
    (assert (Hws :
               ∀ z,
                 existsb
                   (fun '(x, f', y) =>
                      m x && field_eqb f'
                               (Field_call_witness Unknown_arity_code_pointer)
                      && s_sources S y z && s_has_source S z)
                   (f_constructor F)
                 = true ->
                 s_sources S w z = true)
     by (intros z Hz; apply existsb_exists in Hz as ([[x f] y] & Hc & Ht);
         cbn beta iota in Ht;
         apply andb_true_iff in Ht as [Ht _];
         apply andb_true_iff in Ht as [Ht Hyz];
         apply andb_true_iff in Ht as [Hx Hf];
         apply field_eqb_eq in Hf; subst f;
         pose proof (alias_accessor_source _ _ _ closedU base x _ a y Ha
                       (Happ x Hx) Hasb Hc) as Hay;
         assert (Hasy : s_any_source S y = false)
           by (destruct (s_any_source S y) eqn:E; [ | reflexivity ];
               rewrite (any_source_alias _ _ _ closedU y a Hay E) in Hasa;
               discriminate);
         exact (Hsrc z (sources_alias _ _ _ closedU y a z Hyz Hasy Hay Hasa)
                  Hw))).
  - destruct num as [ | n' num']; [ | discriminate ].
    destruct Hch as (_ & _ & _ & Hres & _).
    apply existsb_exists. exists i. split; [ apply in_seq; lia | ].
    apply negb_true_iff. unfold result_has_source_of.
    apply Bool.not_true_iff_false. intros E.
    apply existsb_exists in E as ([[z f] y] & Hc & Ht).
    cbn beta iota in Ht.
    apply andb_true_iff in Ht as [Ht Hy].
    apply andb_true_iff in Ht as [Hz Hf].
    apply field_eqb_eq in Hf. subst f.
    pose proof (alias_accessor_source _ _ _ closedU w z _ r y (Hres i r Hi)
                  (Hws z Hz) Hw Hc) as Hry.
    rewrite (has_source_alias _ _ _ closedU y r Hy Hry) in Hno.
    discriminate.
  - destruct num as [ | n' num']; [ discriminate | ].
    cbn [length] in Hlen. injection Hlen as Hlen.
    destruct Hch as (_ & _ & _ & (v & Hv & Hw') & Hrest).
    pose proof (chain_no_any returns exn called i r Hi Hno _ f' w' Hrest)
      as Hw'0.
    assert (Hasv : s_any_source S v = false).
    { destruct (s_any_source S v) eqn:E; [ | reflexivity ].
      rewrite (any_source_accessor _ _ _ closedU v _ w' E Hw' (wit_nl _))
        in Hw'0.
      discriminate. }
    refine (IH f' w' num' n' _ v w' Hrest Hlen _ Hw' (fun H => H)
              (fun s H _ => H)).
    unfold get_field_sources.
    match goal with
    | |- context [if existsb ?p (f_constructor F) then _ else _] =>
      destruct (existsb p (f_constructor F)) eqn:Eany2
    end; cbn [approx].
    + apply existsb_exists in Eany2 as ([[z f] y] & Hc & Ht).
      cbn beta iota in Ht.
      apply andb_true_iff in Ht as [Ht Hy].
      apply andb_true_iff in Ht as [Hz Hf].
      apply field_eqb_eq in Hf. subst f.
      pose proof (alias_accessor_source _ _ _ closedU w z _ v y Hv
                    (Hws z Hz) Hw Hc) as Hvy.
      rewrite (any_source_alias _ _ _ closedU y v Hvy Hy) in Hasv.
      discriminate.
    + intros x Hx. apply existsb_exists in Hx as ([[z f] y] & Hc & Ht).
      cbn beta iota in Ht.
      apply andb_true_iff in Ht as [Ht _].
      apply andb_true_iff in Ht as [Ht Hyx].
      apply andb_true_iff in Ht as [Hz Hf].
      apply field_eqb_eq in Hf. subst f.
      pose proof (alias_accessor_source _ _ _ closedU w z _ v y Hv
                    (Hws z Hz) Hw Hc) as Hvy.
      assert (Hasy : s_any_source S y = false).
      { destruct (s_any_source S y) eqn:E; [ | reflexivity ].
        rewrite (any_source_alias _ _ _ closedU y v Hvy E) in Hasv.
        discriminate. }
      exact (sources_alias _ _ _ closedU y v x Hyx Hasy Hvy Hasv).
Qed.

(* What the fix needs of a call to prove that it never returns: one of
   unknown arity has a group of arguments, and one of code that is known
   expects of it no more results than its code dep has. *)
Definition returns_ok (ap : apply_expr) : Prop :=
  (ap_call_kind ap = Indirect_unknown_arity -> ap_args_arity ap <> [])
  ∧ ∀ (id : code_id) (cd : code_dep),
      code_id_actually_called F S ap = Some id -> (id, cd) ∈ cds ->
      length (unarize (ap_return_arity ap)) <= length (cd_return cd).

(* A call that returns to a continuation one of whose parameters has no
   source never returns. *)
Lemma call_never_returns (ctx : option code_id)
    (ce : finite_map (list node)) (ap : apply_expr) (ns : list node)
    (r : node) :
  FlambdaReaperFlowProofs.apply_edges G noted (unit_codes e0) ctx ce ap ->
  conts_counted (FlambdaReaperFlowProofs.counts ce) (Apply ap) = true ->
  FlambdaReaperWrapperScheduleProofs.live T ctx -> returns_ok ap ->
  lookup (ap_continuation ap) ce = Some ns -> r ∈ ns ->
  s_has_source S r = false ->
  apply_never_returns F S cds (bound_code_metadata e0) ap = true.
Proof.
  intros (_ & _ & _ & returns & exn & Hret & _ & Hcall) Hcount Hlive
    [Hargs Har] Hk Hr Hno.
  rewrite (Hret ns Hk) in Hcall.
  cbn [conts_counted] in Hcount. apply andb_true_iff in Hcount as [Hcount _].
  unfold count_ok in Hcount.
  rewrite FlambdaReaperWrapperScheduleProofs.lookup_counts, Hk in Hcount.
  cbn [option_map] in Hcount. apply Nat.eqb_eq in Hcount.
  apply In_nth_error in Hr as [i Hi].
  assert (Hlt : i < length (unarize (ap_return_arity ap)))
    by (rewrite <- Hcount; apply nth_error_Some; congruence).
  assert (Halias : ∀ w a,
            FlambdaReaperFlowProofs.cond_alias_edge G ctx w a ->
            s_alias S w a = true).
  { intros w a Hc. destruct ctx as [c | ]; cbn in Hc.
    - exact (alias_propagate _ _ _ closedU _ _ _ (Hlive c eq_refl) Hc).
    - exact (alias_input _ _ _ closedU _ _ Hc). }
  pose proof (SC.schedule_apply_widgets is_local F T Hloc
                Hsched
                (LP.traverse_widgets_read_only u e0))
    as Hwid.
  pose proof (NRS.schedule_known_witnesses
                is_local u e0 T Hloc Hsched) as Hknown.
  destruct (ap_call_kind ap) eqn:Hkind.
  1, 3:
    (apply FlambdaReaperFlowProofs.known_call_edges_of in Hcall;
       [ | rewrite Hkind; discriminate ]);
    destruct Hcall as (w & a & called & _ & Hres & _ & _ & _ & Hcond & Hread);
    pose proof (Halias _ _ Hcond) as Hwa;
    pose proof (Hres i r Hi) as Hrw;
    (assert (Hasw : s_any_source S w = false)
       by (destruct (s_any_source S w) eqn:E; [ | reflexivity ];
           rewrite (has_source_any _ _ _ closedU r
                      (any_source_accessor _ _ _ closedU w _ r E Hrw
                         (ret_nl _))) in Hno;
           discriminate));
    (assert (Hasa : s_any_source S a = false)
       by (destruct (s_any_source S a) eqn:E; [ | reflexivity ];
           rewrite (any_source_alias _ _ _ closedU a w Hwa E) in Hasw;
           discriminate));
    (assert (Hkey : ∀ s y,
               s_sources S a s = true ->
               (s, Field_return_of_call (Normal i), y) ∈ f_constructor F ->
               s_has_source S y = false)
       by (intros s y Hs Hc; destruct (s_has_source S y) eqn:Ey;
           [ | reflexivity ];
           pose proof (sources_alias _ _ _ closedU a w s Hs Hasa Hwa Hasw)
             as Hsw;
           pose proof (alias_accessor_source _ _ _ closedU w s _ r y Hrw Hsw
                         Hasw Hc) as Hry;
           rewrite (has_source_alias _ _ _ closedU y r Ey Hry) in Hno;
           discriminate));
    (assert (Hcallee :
               callee_result_has_source F T (node_of_simple (ap_callee ap)) i
               = false)
       by (unfold callee_result_has_source, result_has_source_at;
           apply Bool.not_true_iff_false; intros E;
           apply existsb_exists in E as ([[a' f] base] & Ha' & Ht);
           cbn beta iota in Ht;
           apply andb_true_iff in Ht as [Ht Hor];
           apply andb_true_iff in Ht as [Hf Hb];
           apply field_eqb_eq in Hf; apply node_eqb_eq in Hb; subst f base;
           destruct (FlambdaReaperWrapperScheduleProofs.widgets_same F T a' a
             _ Hwid
                       Ha' Hread) as [Hany Hsub];
           apply orb_true_iff in Hor as [Hm | Hm];
           [ change (s_any_source S a' = true) in Hm;
             rewrite Hany, Hasa in Hm; discriminate | ];
           apply existsb_exists in Hm as ([a'' s] & Hs & Ht2);
           cbn beta iota in Ht2;
           apply andb_true_iff in Ht2 as [Ha'' Hc];
           apply node_eqb_eq in Ha''; subst a'';
           apply existsb_exists in Hc as ([[s' f'] y] & Hc & Ht3);
           cbn beta iota in Ht3;
           apply andb_true_iff in Ht3 as [Ht3 Hy];
           apply andb_true_iff in Ht3 as [Hs' Hf'];
           apply node_eqb_eq in Hs'; apply field_eqb_eq in Hf'; subst s' f';
           assert (Hsa : s_sources S a s = true)
             by (apply Hsub; apply (mem_pair_In _ _ _); exact Hs);
           change (s_has_source S y = true) in Hy;
           rewrite (Hkey s y Hsa Hc) in Hy; discriminate));
    exact (FlambdaReaperWrapperScheduleProofs.known_never_returns Auto
      is_local u e0
             T Hloc Hsched Hknown slots_read noted deps Hconsts Hnodup Hids
             Hcode_edges ap a i ltac:(rewrite Hkind; discriminate) Hread
             Hcallee Hlt Har).
  (* A call of unknown arity. *)
  specialize (Hargs eq_refl).
  unfold FlambdaReaperFlowProofs.call_edges in Hcall. rewrite Hkind in Hcall.
  destruct Hcall as (ws & a & called & Hlen & Hchain & _ & Hhd & Hread).
  rewrite (call_groups_length ap Hargs) in Hlen.
  destruct ws as [ | w ws']; [ destruct (ap_args_arity ap); cbn in Hlen;
                               congruence | ].
  pose proof (Halias _ _ (Hhd w eq_refl)) as Hwa.
  unfold FlambdaReaperFlowProofs.call_groups in Hchain.
  pose proof (call_groups_length ap Hargs) as Hglen.
  unfold FlambdaReaperFlowProofs.call_groups in Hglen.
  destruct (at_least_one_group _) as [ | g gs];
    [ destruct (ap_args_arity ap); cbn in Hglen; congruence | ].
  cbn [combine] in Hchain.
  pose proof (chain_no_any _ _ _ i r Hi Hno _ g w Hchain) as Hw.
  unfold apply_never_returns, code_id_actually_called. rewrite Hkind.
  destruct (ap_callee ap) as [x | sym | c0] eqn:Hcallee; cbv zeta.
  3:{ exfalso. cbn [node_of_simple] in Hread.
      pose proof (any_source_input _ _ _ closedU _ Hconsts) as Hac.
      pose proof (any_source_accessor _ _ _ closedU _ _ a Hac Hread
                    (wit_nl _)) as Haa.
      rewrite (any_source_alias _ _ _ closedU a w Hwa Haa) in Hw.
      discriminate. }
  all: remember (map (fun c => length (unarize_component c))
                   (ap_args_arity ap)) as num eqn:Hnum;
    assert (Hnl : length num = length (ap_args_arity ap))
      by (rewrite Hnum; apply length_map);
    destruct num as [ | n num']; [ destruct (ap_args_arity ap);
                                   cbn in Hnl; congruence | ];
    refine (chain_never_returns _ _ _ i r _ Hi Hno Hlt _ g w num' n _
              _ a Hchain _ _ Hread _ _);
    [ rewrite length_combine; cbn in Hlen, Hglen, Hnl; lia
    | unfold get_direct_sources, approx;
      match goal with
      | |- context [if s_any_source S ?n then _ else _] =>
        destruct (s_any_source S n) eqn:E; [ reflexivity | ]
      end;
      intros y Hy; apply andb_true_iff in Hy as [Hy _]; exact Hy
    | intros Haa; exact (any_source_alias _ _ _ closedU a w Hwa Haa)
    | intros s Hs Hw0;
      assert (Hasa : s_any_source S a = false)
        by (destruct (s_any_source S a) eqn:E; [ | reflexivity ];
            rewrite (any_source_alias _ _ _ closedU a w Hwa E) in Hw0;
            discriminate);
      exact (sources_alias _ _ _ closedU a w s Hs Hasa Hwa Hw0) ].
Qed.

Variable cannot_change : list node.
Variable unboxed : list (node * unboxed_fields).
Variable ff : positive.
Variable changed : list (node * closure_repr).
Variable pdc : bool.

Abbreviation rebuild :=
  (rebuild_expr_u true F S (fun n => mem_node n cannot_change) cds pdc
     (static_names code_ids_bound e0) (bound_code_metadata e0) unboxed ff
     changed None).
Abbreviation rebuild_handler :=
  (rebuild_handler_u true F S (fun n => mem_node n cannot_change) cds pdc
     (static_names code_ids_bound e0) (bound_code_metadata e0) unboxed ff
     changed None).
Abbreviation calls :=
  (rebuilt_calls S (fun n => mem_node n cannot_change) cds
     (static_names code_ids_bound e0) unboxed).
Abbreviation handler_calls :=
  (handler_rebuilt_calls S (fun n => mem_node n cannot_change) cds
     (static_names code_ids_bound e0) unboxed).
Abbreviation edges :=
  (FlambdaReaperFlowProofs.expr_edges G noted deps cds (unit_kept e0)
     (unit_codes e0) (static_names symbols_of_binding e0) slots_read False).
Abbreviation handler_edges :=
  (FlambdaReaperFlowProofs.handler_edges G noted deps cds (unit_kept e0)
     (unit_codes e0) (static_names symbols_of_binding e0) slots_read False).

Lemma lookup_map_none {B : Type} (k : positive)
    (hs : list (positive * continuation_handler))
    (g : continuation_handler -> B) :
  k ∉ map fst hs -> lookup k (map (fun '(k', h) => (k', g h)) hs) = None.
Proof.
  induction hs as [ | [k' h] hs IH]; intros H; [ reflexivity | ].
  cbn [map lookup Keyed.lookup].
  destruct (Pos.eqb k k') eqn:E.
  - apply Pos.eqb_eq in E. subst k'. exfalso. apply H. left. reflexivity.
  - apply IH. intros H'. apply H. right. exact H'.
Qed.

Lemma traps_of (k : continuation) (ac : apply_cont) :
  k ∈ apply_cont_continuations ac -> k <> ac_continuation ac ->
  traps k ac = true.
Proof.
  unfold apply_cont_continuations, traps.
  intros [H | H] Hne; [ congruence | ].
  destruct (ac_trap_action ac); [ | destruct H ].
  destruct H as [<- | []]. apply Pos.eqb_refl.
Qed.

(* An [Apply_cont] to [k], one of whose parameters has no source, is
   rebuilt as [Invalid]; [k] is free only by a trap action. *)
Lemma ac_not_free (ctx : option code_id) (ce : finite_map (list node))
    (en : unbox_env) (ac : apply_cont) (k : continuation) (ns : list node)
    (r : node) :
  FlambdaReaperFlowProofs.apply_cont_edges G noted ce ac ->
  count_ok (FlambdaReaperFlowProofs.counts ce) (ac_continuation ac)
    (length (ac_args ac))
  = true ->
  lookup k ce = Some ns -> r ∈ ns -> s_has_source S r = false ->
  traps k ac = false ->
  k ∉ fc (rebuild_apply_cont_u S unboxed en ac).
Proof.
  intros He Hc Hk Hr Hno Ht Hin.
  apply fc_apply_cont in Hin as [Hin Hne].
  destruct (Pos.eq_dec k (ac_continuation ac)) as [-> | Hneq].
  - rewrite (ac_no_source ce ac ns r He Hc Hk Hr Hno) in Hne.
    discriminate (Hne eq_refl).
  - rewrite (traps_of k ac Hin Hneq) in Ht. discriminate.
Qed.

Ltac peel IH Hin :=
  first
    [ exact (IH _ Hin)
    | eapply IH; eapply fc_unboxed_set; exact Hin
    | eapply IH; eapply fc_unboxed_binding; exact Hin
    | eapply IH; eapply fc_changed_binding; exact Hin
    | eapply IH; eapply fc_let_u; exact Hin ].

Lemma no_return :
  (∀ e : expr, ∀ ctx ce ds k ns r,
     edges ctx ce e ->
     conts_counted (FlambdaReaperFlowProofs.counts ce) e = true ->
     binds_statics e = false ->
     FlambdaReaperWrapperScheduleProofs.live T ctx ->
     (∀ ads ap, (ads, ap) ∈ calls ds e -> returns_ok ap) ->
     lookup k ce = Some ns -> r ∈ ns -> s_has_source S r = false ->
     (k ∈ free_continuations e -> raises_to k e = false) ->
     ∀ en, k ∉ fc (rebuild en e))
  ∧ (∀ h : continuation_handler, ∀ ctx ce ds k ns r,
       handler_edges ctx ce h ->
       handler_conts_counted (FlambdaReaperFlowProofs.counts ce) h = true ->
       handler_binds_statics h = false ->
       FlambdaReaperWrapperScheduleProofs.live T ctx ->
       (∀ ads ap, (ads, ap) ∈ handler_calls ds h -> returns_ok ap) ->
       lookup k ce = Some ns -> r ∈ ns -> s_has_source S r = false ->
       (k ∈ handler_free_continuations h -> handler_raises_to k h = false) ->
       ∀ en dc decs,
         k ∉ free_continuations_of_handler (rebuild_handler en dc decs h)).
Proof.
  apply FlambdaReaperFlowProofs.expr_handler_ind.
  - (* Let *)
    intros x kind d body IH ctx ce ds k ns r [_ He] Hc Hb Hl Hcalls Hk Hr
      Hno Hx en Hin.
    specialize (fun en => IH ctx ce ds k ns r He Hc Hb Hl Hcalls Hk Hr Hno Hx
                            en).
    cbn [rebuild_expr_u] in Hin.
    repeat match type of Hin with
    | context [if ?b then _ else _] => destruct b
    | context [match ?x with _ => _ end] => destruct x
    end;
    cbn [free_continuations_of_expr] in Hin;
    first [ destruct Hin | peel IH Hin ].
  - (* Let_static: a body of code binds nothing. *)
    intros bindings body _ IH ctx ce ds k ns r [_ He] Hc Hb Hl Hcalls Hk Hr
      Hno Hx en Hin.
    cbn [binds_statics] in Hb. apply orb_false_iff in Hb as [Hbs Hb].
    cbn [rebuild_expr_u free_continuations_of_expr] in Hin.
    apply in_app_or in Hin as [Hin | Hin].
    + apply in_flat_map in Hin as (b' & Hb' & Hin).
      apply in_flat_map in Hb' as (b & Hbin & Hb').
      destruct b as [id c | id | sym const].
      * assert (H : existsb binding_binds bindings = true)
          by (apply existsb_exists; exists (Bind_code id c); auto).
        congruence.
      * destruct Hb' as [<- | []]. destruct Hin.
      * assert (H : existsb binding_binds bindings = true)
          by (apply existsb_exists; exists (Bind_symbol sym const); auto).
        congruence.
    + exact (IH ctx ce ds k ns r He Hc Hb Hl
               (fun ads ap H => Hcalls ads ap (in_or_app _ _ _ (or_intror H)))
               Hk Hr Hno Hx _ Hin).
  - (* Let_cont_non_recursive *)
    intros k' h body IHh IH ctx ce ds k ns r [Hh He] Hc Hb Hl Hcalls Hk Hr
      Hno Hx en.
    cbn [conts_counted] in Hc. apply andb_true_iff in Hc as [Hch Hc].
    cbn [binds_statics] in Hb. apply orb_false_iff in Hb as [Hbh Hb].
    cbn [free_continuations raises_to] in Hx.
    assert (Hxh : k ∈ handler_free_continuations h ->
                  handler_raises_to k h = false).
    { intros H.
      assert (H' : k ∈ handler_free_continuations h
                     ++ without [k'] (free_continuations body))
        by (apply in_or_app; left; exact H).
      apply Hx in H'. apply orb_false_iff in H' as [H' _]. exact H'. }
    pose proof (IHh ctx ce ds k ns r Hh Hch Hbh Hl
                  (fun ads ap H =>
                     Hcalls ads ap (in_or_app _ _ _ (or_introl H)))
                  Hk Hr Hno Hxh) as IHh'.
    assert (Hbody : k <> k' -> ∀ en',
              k ∉ fc (rebuild en' body)).
    { intros Hne en'.
      refine (IH ctx ((k', FlambdaReaperTraversal.handler_params h) :: ce)
                _ k ns r He Hc Hb Hl
                (fun ads ap H => Hcalls ads ap (in_or_app _ _ _ (or_intror H)))
                _ Hr Hno _ en').
      - cbn [lookup Keyed.lookup].
        destruct (Pos.eqb k k') eqn:E; [ apply Pos.eqb_eq in E; congruence | ].
        exact Hk.
      - intros H.
        assert (H' : k ∈ handler_free_continuations h
                       ++ without [k'] (free_continuations body)).
        { apply in_or_app. right. unfold without. apply filter_In.
          split; [ exact H | ]. apply negb_true_iff.
          destruct (among k [k']) eqn:E; [ | reflexivity ].
          apply FlambdaMapProofs.among_In in E. destruct E as [E | []].
          congruence. }
        apply Hx in H'. apply orb_false_iff in H' as [_ H']. exact H'. }
    cbn [rebuild_expr_u]. intros Hin.
    destruct (among k' (fc (rebuild _ body))) eqn:Hk'.
    + cbn [free_continuations_of_expr] in Hin.
      apply in_app_or in Hin as [Hin | Hin]; [ exact (IHh' _ _ _ Hin) | ].
      apply in_without_inv in Hin as [Hin Hne].
      refine (Hbody _ _ Hin). intros ->. apply Hne. left. reflexivity.
    + destruct (Pos.eq_dec k k') as [-> | Hne].
      * apply FlambdaMapProofs.among_In in Hin. congruence.
      * exact (Hbody Hne _ Hin).
  - (* Let_cont_recursive *)
    intros handlers body IHh IH ctx ce ds k ns r [Hhs He] Hc Hb Hl Hcalls Hk
      Hr Hno Hx en.
    cbn [conts_counted] in Hc. apply andb_true_iff in Hc as [Hch Hc].
    rewrite FlambdaReaperWrapperScheduleProofs.counts_rec in Hch, Hc.
    rewrite forallb_forall in Hch.
    cbn [binds_statics] in Hb. apply orb_false_iff in Hb as [Hbh Hb].
    cbn [free_continuations raises_to] in Hx.
    cbn [rebuild_expr_u free_continuations_of_expr]. intros Hin.
    apply in_without_inv in Hin as [Hin Hnot].
    assert (Hnot' : k ∉ map fst handlers).
    { intros H. apply Hnot. rewrite map_map.
      erewrite map_ext; [ exact H | ]. intros [k0 h0]. reflexivity. }
    assert (Hk' : lookup k (FlambdaReaperFlowProofs.rec_conts ce handlers)
                  = Some ns).
    { unfold FlambdaReaperFlowProofs.rec_conts.
      rewrite FlambdaMapProofs.lookup_app.
      rewrite (lookup_map_none k handlers _ Hnot'). exact Hk. }
    assert (Hin_e : ∀ k0, k0 ∉ map fst handlers ->
               k0 ∈ flat_map (fun '(_, h) => handler_free_continuations h)
                      handlers
                    ++ free_continuations body ->
               k0 ∈ without (map fst handlers)
                      (flat_map
                         (fun '(_, h) => handler_free_continuations h) handlers
                       ++ free_continuations body)).
    { intros k0 Hn H. unfold without. apply filter_In. split; [ exact H | ].
      apply negb_true_iff. destruct (among k0 (map fst handlers)) eqn:E;
        [ | reflexivity ].
      apply FlambdaMapProofs.among_In in E. contradiction. }
    apply in_app_or in Hin as [Hin | Hin].
    + apply in_flat_map in Hin as ([k0 h'] & Hkh & Hin).
      apply in_map_iff in Hkh as ([k1 h1] & [= <- <-] & Hkh).
      refine (IHh k1 h1 Hkh ctx _ _ k ns r
                (proj1 (FlambdaMapProofs.every_in _ _ _) Hhs _ Hkh)
                (Hch _ Hkh) _ Hl _ Hk' Hr Hno _ _ _ _ Hin).
      * destruct (handler_binds_statics h1) eqn:E; [ | reflexivity ].
        rewrite <- Hbh. symmetry.
        apply existsb_exists. exists (k1, h1). auto.
      * intros ads ap H. apply (Hcalls ads). apply in_or_app. left.
        apply in_flat_map. exists (k1, h1). split; [ exact Hkh | exact H ].
      * intros H.
        assert (H' := Hin_e k Hnot'
                        (in_or_app _ _ _
                           (or_introl (proj2 (in_flat_map _ _ _)
                                         (ex_intro _ (k1, h1) (conj Hkh H)))))).
        apply Hx in H'. apply orb_false_iff in H' as [H' _].
        destruct (handler_raises_to k h1) eqn:E; [ | reflexivity ].
        rewrite <- H'. symmetry. apply existsb_exists. exists (k1, h1). auto.
    + refine (IH ctx _ _ k ns r He Hc Hb Hl _ Hk' Hr Hno _ _ Hin).
      * intros ads ap H. apply (Hcalls ads). apply in_or_app. right. exact H.
      * intros H.
        assert (H' := Hin_e k Hnot' (in_or_app _ _ _ (or_intror H))).
        apply Hx in H'. apply orb_false_iff in H' as [_ H']. exact H'.
  - (* Apply: a call to [k] never returns. *)
    intros ap ctx ce ds k ns r He Hc _ Hl Hcalls Hk Hr Hno Hx en Hin.
    cbn [rebuild_expr_u] in Hin.
    apply fc_apply in Hin as [-> | [-> Hnr]].
    + cbn [free_continuations raises_to] in Hx.
      rewrite Pos.eqb_refl in Hx.
      discriminate (Hx (or_intror (or_introl eq_refl))).
    + rewrite (call_never_returns ctx ce ap ns r He Hc Hl
                 (Hcalls _ ap (or_introl eq_refl)) Hk Hr Hno) in Hnr.
      discriminate.
  - (* Apply_cont *)
    intros ac ctx ce ds k ns r He Hc _ _ _ Hk Hr Hno Hx en.
    cbn [rebuild_expr_u].
    cbn [conts_counted] in Hc.
    intros Hin. pose proof Hin as Hin'.
    apply fc_apply_cont in Hin' as [Hin' _].
    cbn [free_continuations raises_to] in Hx.
    exact (ac_not_free ctx ce en ac k ns r He Hc Hk Hr Hno (Hx Hin') Hin).
  - (* Switch *)
    intros scrutinee arms ctx ce ds k ns r He Hc _ _ _ Hk Hr Hno Hx en.
    cbn [rebuild_expr_u]. intros Hin.
    apply fc_switch in Hin as (d & ac & Hac & Hin & Hne).
    assert (Harm : (d, ac) ∈ arms).
    { apply (FlambdaMapProofs.keyed_in_compact Z.eqb Z.eqb_eq) in Hac.
      exact (FlambdaMapProofs.keyed_lookup_in Z.eqb Z.eqb_eq d ac arms Hac). }
    cbn [FlambdaReaperFlowProofs.expr_edges] in He.
    pose proof (proj1 (FlambdaMapProofs.every_in _ _ _) He _ Hac) as Heac.
    cbn beta iota in Heac.
    cbn [conts_counted] in Hc. rewrite forallb_forall in Hc.
    pose proof (Hc _ Harm) as Hcac. cbn beta iota in Hcac.
    cbn [free_continuations raises_to] in Hx.
    assert (Ht : traps k ac = false).
    { destruct (traps k ac) eqn:E; [ | reflexivity ].
      assert (H : k ∈ flat_map (fun arm => apply_cont_continuations (snd arm))
                        arms)
        by (apply in_flat_map; exists (d, ac);
            split; [ exact Harm | exact Hin ]).
      specialize (Hx H). rewrite <- Hx. symmetry.
      apply existsb_exists. exists (d, ac). split; [ exact Harm | exact E ]. }
    destruct (Pos.eq_dec k (ac_continuation ac)) as [-> | Hneq].
    + rewrite (ac_no_source ce ac ns r Heac Hcac Hk Hr Hno) in Hne.
      discriminate (Hne eq_refl).
    + rewrite (traps_of k ac Hin Hneq) in Ht. discriminate.
  - intros ctx ce ds k ns r _ _ _ _ _ _ _ _ _ en Hin. exact Hin.
  - (* A handler *)
    intros params metadata handler IH ctx ce ds k ns r He Hc Hb Hl Hcalls Hk
      Hr Hno Hx en dc decs.
    cbn [rebuild_handler_u free_continuations_of_handler].
    destruct (dc && _); [ intros [] | ].
    exact (IH ctx ce ds k ns r He Hc Hb Hl Hcalls Hk Hr Hno Hx _).
Qed.

(* The calls of code that is used are calls of the unit. *)
Lemma code_calls_in_unit (id : code_id) (c : code) :
  is_code_id_used S id = true ->
  (∀ e : expr, ∀ ds, (id, c) ∈ unit_codes e ->
     ∀ ads ap,
       (ads, ap)
       ∈ code_rebuilt_calls S (fun n => mem_node n cannot_change) cds
           (static_names code_ids_bound e0) unboxed id c ->
       (ads, ap) ∈ calls ds e)
  ∧ (∀ h : continuation_handler, ∀ ds, (id, c) ∈ handler_unit_codes h ->
       ∀ ads ap,
         (ads, ap)
         ∈ code_rebuilt_calls S (fun n => mem_node n cannot_change) cds
             (static_names code_ids_bound e0) unboxed id c ->
         (ads, ap) ∈ handler_calls ds h).
Proof.
  intros Hused. apply FlambdaReaperFlowProofs.expr_handler_ind;
    cbn [unit_codes handler_unit_codes rebuilt_calls handler_rebuilt_calls].
  - intros x kind d body IH ds Hin ads ap H. exact (IH ds Hin ads ap H).
  - intros bindings body _ IH ds Hin ads ap H.
    apply in_app_or in Hin as [Hin | Hin];
      [ | apply in_or_app; right; exact (IH ds Hin ads ap H) ].
    apply in_or_app. left.
    apply in_flat_map in Hin as (b & Hbin & Hin).
    destruct b as [id' c' | id' | sym const]; cbn in Hin;
      [ | destruct Hin | destruct Hin ].
    destruct Hin as [[= -> ->] | []].
    apply in_flat_map. exists (Bind_code id c). split; [ exact Hbin | ].
    cbn [binding_rebuilt_calls]. rewrite Hused. exact H.
  - intros k h body IHh IH ds Hin ads ap H.
    apply in_app_or in Hin as [Hin | Hin]; apply in_or_app;
      [ left; exact (IHh ds Hin ads ap H)
      | right; exact (IH _ Hin ads ap H) ].
  - intros handlers body IHh IH ds Hin ads ap H.
    apply in_app_or in Hin as [Hin | Hin]; apply in_or_app;
      [ left | right; exact (IH _ Hin ads ap H) ].
    apply in_flat_map in Hin as ([k h] & Hkh & Hin).
    apply in_flat_map. exists (k, h).
    split; [ exact Hkh | exact (IHh k h Hkh _ Hin ads ap H) ].
  - intros ap0 ds [].
  - intros ac ds [].
  - intros scrutinee arms ds [].
  - intros ds [].
  - intros params metadata handler IH ds Hin ads ap H.
    exact (IH ds Hin ads ap H).
Qed.

End Flow.

End CheckNeverReturnsS.

Theorem schedule_check_never_returns_auto :
  schedule_check_never_returns_auto_statement.
Proof.
  intros is_local u e T cannot_change unboxed ff changed pdc F code_deps S
    Hloc Hslots Hfrag Hsched Hwf Hcalls id c Hc Hused.
  subst F code_deps S.
  destruct (code_never_returns _ _ id) eqn:Hnr;
    [ cbn [andb] | reflexivity ].
  destruct (FlambdaReaperWrapperScheduleProofs.unit_facts Auto u e
              (∀ f : field, is_local f = false) Hfrag Hslots)
    as (noted & deps & Hedges & Hconsts & _ & Hnodup & Hids).
  pose proof (fun id c Hc =>
                proj1 (FlambdaReaperWrapperScheduleProofs.unit_codes_edges
                         _ _ _ _ _ _ _ _ _)
                  e None (unit_conts u) Hedges id c Hc) as Hcode_edges.
  pose proof (proj1 FlambdaReaperRebuildProofs.unit_codes_exn_wf e Hwf id c Hc)
    as Hcwf.
  pose proof (proj1 (CheckNeverReturnsS.code_calls_in_unit u e T cannot_change
                       unboxed id c
                       Hused) e [] Hc) as Hcu.
  pose proof (Hcode_edges id c Hc) as Hce.
  destruct c as [params my_closure ret exn metadata body].
  cbn [FlambdaReaperFlowProofs.code_edges] in Hce.
  destruct Hce as (cd & Hcd & _ & _ & _ & _ & Hlen & _ & _ & Hne & Hbs & Hcc
                   & Hbe).
  pose proof (FlambdaReaperFlowProofs.lookup_nodup_in _ _ _ Hnodup Hcd)
    as Hlookup.
  unfold code_never_returns in Hnr. rewrite Hlookup in Hnr.
  apply existsb_exists in Hnr as (r & Hr & Hno). apply negb_true_iff in Hno.
  cbn [code_exn_handlers_well_formed] in Hcwf.
  apply andb_true_iff in Hcwf as [Hcwf _].
  apply andb_true_iff in Hcwf as [Hways _].
  unfold ways_out_well_formed in Hways. rewrite forallb_forall in Hways.
  assert (Hx : ret ∈ free_continuations body -> raises_to ret body = false).
  { intros H. specialize (Hways ret H). cbv beta in Hways.
    destruct (Pos.eqb ret exn) eqn:E;
      [ apply Pos.eqb_eq in E; congruence | ].
    apply andb_true_iff in Hways as [Hw _]. apply negb_true_iff in Hw.
    exact Hw. }
  apply Bool.not_true_iff_false. intros Hin.
  apply FlambdaMapProofs.among_In in Hin.
  cbn [rebuild_code_u code_return_continuation] in Hin.
  assert (Hcounted :
            conts_counted
              (FlambdaReaperFlowProofs.counts
                 [(exn, [cd_exn cd]); (ret, cd_return cd)])
              body
            = true).
  { unfold FlambdaReaperFlowProofs.counts. cbn [map length]. rewrite Hlen.
    exact Hcc. }
  assert (Hret : lookup ret [(exn, [cd_exn cd]); (ret, cd_return cd)]
                 = Some (cd_return cd)).
  { cbn [lookup Keyed.lookup].
    destruct (Pos.eqb ret exn) eqn:E; [ apply Pos.eqb_eq in E; congruence | ].
    rewrite Pos.eqb_refl. reflexivity. }
  pose proof (FlambdaReaperWrapperScheduleProofs.used_code_live T
                (CSP.schedule_used_code_ids Auto
                   is_local u e T Hloc Hsched)
                id Hused) as Hlive.
  match type of Hin with
  | context [code_body (match ?x with _ => _ end)] => destruct x
  end; cbn [code_body] in Hin;
  (destruct (existsb _ _); [ destruct Hin | ]);
  exact (proj1 (CheckNeverReturnsS.no_return is_local u e T Hloc Hsched _ noted
                  deps Hconsts
                  Hnodup Hids Hcode_edges cannot_change unboxed ff changed pdc)
           body (Some id) _ _ ret (cd_return cd) r Hbe Hcounted Hbs Hlive
           (fun ads ap H => Hcalls ads ap (Hcu ads ap H)) Hret Hr Hno Hx
           _ Hin).
Qed.
