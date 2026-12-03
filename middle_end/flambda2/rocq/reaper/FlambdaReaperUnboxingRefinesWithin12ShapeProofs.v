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

(* The facts of the traversal of the first rebuilt unit of a unit of the
   plain class of FlambdaReaperUnboxingRefinesWithin4Spec.v, as in
   FlambdaReaperUnboxingRefinesWithin10ShapeProofs.v, where a parameter of
   a handler may be of kind [Region] or [Rec_info] if it passes a test
   [nu]. Nothing here needs review.

   The first rebuild keeps a parameter of a handler where it has a use,
   where it is the first of an exception handler, and wherever its kind
   is [Region] or [Rec_info] ([is_var_used]). Where every parameter of a
   handler of such a kind passes [nu] ([params_ok] of [pkn]), a parameter
   that the first rebuild keeps has a use, is the first of an exception
   handler, or passes [nu] ([rb_used], [rebuilt_used]), and [param_good]
   accepts the parameters that pass [nu]. The rest is the proof of
   FlambdaReaperUnboxingRefinesWithin10ShapeProofs.v, with [nu] a
   variable of the file. *)

From Stdlib Require Import ZArith List Bool PeanoNat Lia.
From OxCamlStdlib Require Import OxCamlLogic OxCamlList.
From OxCamlFlambda2 Require Import FlambdaKindModel FlambdaModel
  FlambdaPrimitiveModel FlambdaMapSpec FlambdaMapProofs FlambdaBindersSpec
  FlambdaWellFormedSpec FlambdaNameAbstractionSpec FlambdaRenameApartSpec
  FlambdaReaperGraphSpec FlambdaReaperTraversal FlambdaReaperSolution
  FlambdaReaperRebuild
  FlambdaReaperUnboxingRefinesWithinSpec
  FlambdaReaperUnboxingRefinesWithin4Spec
  FlambdaReaperUnboxingRefinesWithin5Spec
  FlambdaReaperUnboxingRefinesWithin10Spec
  FlambdaReaperUnboxingRefinesWithin12Spec
  FlambdaReaperUnboxingRefinesWithin4SimProofs
  FlambdaReaperUnboxingRefinesWithin5SimProofs.
From OxCamlFlambda2 Require FlambdaReaperUnboxingRefinesWithin8SimProofs
  FlambdaReaperUnboxingRefinesWithin6PoisonProofs
  FlambdaReaperUnboxingRefinesWithin7CalleeProofs.
From OxCamlFlambda2 Require FlambdaReaperFlowProofs.
Import ListNotations.

(* Abbreviations of the names this file uses from other modules: an
   alias of a module would copy its whole signature into this file. *)
Module W8S.
  Import FlambdaReaperUnboxingRefinesWithin8SimProofs.
  Abbreviation named_cases := named_cases (only parsing).
  Abbreviation rebuild_let_closure := rebuild_let_closure (only parsing).
  Abbreviation rebuild_let_other := rebuild_let_other (only parsing).
  Abbreviation rebuild_apply_plain := rebuild_apply_plain (only parsing).
End W8S.
Module W6PP.
  Import FlambdaReaperUnboxingRefinesWithin6PoisonProofs.
  Abbreviation prepare_fold_facts := prepare_fold_facts (only parsing).
End W6PP.
Module W7C.
  Import FlambdaReaperUnboxingRefinesWithin7CalleeProofs.
  Abbreviation rebuilt_code_plain := rebuilt_code_plain (only parsing).
End W7C.
Module W5S.
  Import FlambdaReaperUnboxingRefinesWithin5SimProofs.
  Abbreviation unit_calls_ok_term := unit_calls_ok_term (only parsing).
End W5S.

(* ======================================================================== *)
(* The lets and parameters of the first rebuilt unit                        *)
(* ======================================================================== *)

(* The test that a parameter of kind [Region] or [Rec_info] passes. *)
Section NU.

Variable nu : node -> bool.

Definition pkn (x : variable) (kind : flambda_kind) : bool :=
  value_or_naked kind || nu (Node_variable x).

Definition first_is (p : variable) (params : list variable) : bool :=
  match params with
  | q :: _ => Pos.eqb p q
  | [] => false
  end.

(* A [Let] of a kind of value or number has a variable with a use; a
   parameter of a handler has a use, is the first of an exception
   handler of a non-recursive [Let_cont] ([nonrec]), or passes [nu]. *)
Fixpoint rb_used (sol : solution) (e : expr) : bool :=
  match e with
  | Let x kind _ body =>
    (negb (value_or_naked kind) || s_has_usage sol (Node_variable x))
    && rb_used sol body
  | Let_static _ body => rb_used sol body
  | Let_cont_non_recursive _ h body =>
    handler_used sol true h && rb_used sol body
  | Let_cont_recursive handlers body =>
    forallb (fun '(_, h) => handler_used sol false h) handlers
    && rb_used sol body
  | Apply _ | Apply_cont _ | Switch _ _ | Invalid => true
  end
with handler_used (sol : solution) (nonrec : bool)
    (h : continuation_handler) {struct h} : bool :=
  match h with
  | Handler params md body =>
    forallb
      (fun p =>
         s_has_usage sol (Node_variable p)
         || (nonrec && hm_is_exn_handler md && first_is p params)
         || nu (Node_variable p))
      params
    && rb_used sol body
  end.

(* A call whose callee is not a constant. *)
Definition callee_ok (ap : apply_expr) : bool :=
  match ap_callee ap with
  | Const _ => false
  | Var _ | Symbol _ => true
  end.

(* The first parameter of an exception handler, which the mask keeps, is
   the first that the handler rebuilt keeps. *)
Lemma first_kept (sol : solution) (params : list variable)
    (kinds : list flambda_kind) (p : variable) :
  first_is p params = true ->
  first_is p
    (filter_kept (params_to_keep sol true (with_kinds params kinds)) params)
  = true.
Proof.
  destruct params as [ | q rest]; [ discriminate | ]. cbn [first_is].
  intros E. apply Pos.eqb_eq in E. subst q.
  destruct kinds as [ | k kinds]; cbn [with_kinds params_to_keep map];
    cbn [filter_kept]; rewrite Pos.eqb_refl, ?orb_true_r; cbn [andb orb];
    rewrite ?orb_true_r; cbn; apply Pos.eqb_refl.
Qed.

(* A parameter that the mask keeps has a use, is the first of an
   exception handler, or passes [nu]. *)
Lemma kept_param_used (sol : solution) (exn : bool) :
  ∀ (params : list variable) (kinds : list flambda_kind) (p : variable),
    forallb (fun '(x, kind) => pkn x kind) (with_kinds params kinds)
    = true ->
    p ∈ filter_kept (params_to_keep sol exn (with_kinds params kinds))
          params ->
    s_has_usage sol (Node_variable p) = true
    ∨ (exn = true ∧ first_is p params = true)
    ∨ nu (Node_variable p) = true.
Proof.
  intros params kinds p Hv Hin.
  unfold params_to_keep in Hin.
  set (ps := with_kinds params kinds) in *.
  assert (Hgen : ∀ (l : list (variable * flambda_kind))
                   (xs : list variable),
            map fst l = xs ->
            forallb (fun '(x, kind) => pkn x kind) l = true ->
            p ∈ filter_kept
                  (map (fun '(x, kind) =>
                          is_var_used sol x kind
                          || (exn && match ps with
                                     | (first, _) :: _ => Pos.eqb x first
                                     | [] => false
                                     end)) l) xs ->
            s_has_usage sol (Node_variable p) = true
            ∨ (exn && match ps with
                      | (first, _) :: _ => Pos.eqb p first
                      | [] => false
                      end) = true
            ∨ nu (Node_variable p) = true).
  { induction l as [ | [x kind] l IH]; intros xs Exs Hl Hp;
      cbn [map] in Exs; subst xs; [ destruct Hp | ].
    cbn [forallb] in Hl. apply andb_true_iff in Hl as [Hk Hl].
    cbn [map filter_kept] in Hp.
    destruct (is_var_used sol x kind || _) eqn:Ek.
    - destruct Hp as [<- | Hp]; [ | exact (IH _ eq_refl Hl Hp) ].
      apply orb_true_iff in Ek as [Ek | Ek];
        [ | right; left; exact Ek ].
      unfold is_var_used in Ek. unfold pkn in Hk.
      destruct kind; cbn in Hk;
        first [ left; exact Ek | right; right; exact Hk ].
    - exact (IH _ eq_refl Hl Hp). }
  assert (Hmap : map fst ps = params).
  { unfold ps. clear. revert kinds. induction params as [ | x xs IH];
      intros kinds; [ reflexivity | ].
    destruct kinds; cbn; f_equal; apply IH. }
  destruct (Hgen ps params Hmap Hv Hin) as [H | [H | H]];
    [ left; exact H | right; left | right; right; exact H ].
  apply andb_true_iff in H as [He H]. split; [ exact He | ].
  unfold ps in H. destruct params as [ | q rest]; [ destruct Hin | ].
  cbn [first_is]. destruct kinds; exact H.
Qed.

Section Rebuilt.

Variable F : facts.
Variable sol : solution.
Variable pdc : bool.
Variable pres : should_preserve_direct_calls.
Variables ucids prepared : list code_id.
Variable ff : positive.

Local Abbreviation rb := (rebuild_expr F sol pdc ucids ff None).
Local Abbreviation rh := (rebuild_handler F sol pdc ucids ff None).

(* The first rebuild of a term of the class whose parameters of handlers
   are of kinds of values or pass [nu] keeps lets with a use, and
   parameters with a use, first of an exception handler, or that pass
   [nu]. *)
Lemma rebuilt_used :
  (∀ e, plain_expr e = true -> params_ok pkn e = true -> ∀ en,
     env_projections en = [] ->
     plain_rebuild_expr F sol pdc pres ucids prepared (rconts en) e = true ->
     rb_used sol (rb en e) = true)
  ∧ (∀ h, plain_handler h = true -> handler_params_ok pkn h = true ->
       ∀ en dc (nonrec : bool),
       env_projections en = [] ->
       plain_rebuild_handler F sol pdc pres ucids prepared (rconts en) h
       = true ->
       handler_used sol nonrec
         (rh en dc
            (handler_mask sol (nonrec && handler_is_exn_handler h) h) h)
       = true).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> params_ok pkn e = true -> ∀ en,
              env_projections en = [] ->
              plain_rebuild_expr F sol pdc pres ucids prepared (rconts en) e
              = true ->
              rb_used sol (rb en e) = true)
           (fun h => plain_handler h = true -> handler_params_ok pkn h = true ->
              ∀ en dc (nonrec : bool),
              env_projections en = [] ->
              plain_rebuild_handler F sol pdc pres ucids prepared (rconts en)
                h = true ->
              handler_used sol nonrec
                (rh en dc
                   (handler_mask sol (nonrec && handler_is_exn_handler h) h)
                   h)
              = true)).
  - intros x kind d body IH Hp Hv en Hpr Hpl.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hn Hb].
    cbn [params_ok] in Hv.
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [_ Hpl].
    pose proof (IH Hb Hv (bind_variables en [(x, kind)]) eq_refl Hpl) as IH'.
    destruct (W8S.named_cases kind d Hn)
      as [(slot & f & id & vs & -> & Hvn) | (Hnc & Hns)].
    + rewrite (W8S.rebuild_let_closure F sol pdc ucids ff en x kind slot f id
                 vs body Hpr).
      destruct (is_dead_var sol x kind); [ reflexivity | ].
      destruct (is_var_used sol x kind) eqn:Eu; [ | exact IH' ].
      cbn [rb_used]. rewrite IH', andb_true_r.
      unfold is_var_used in Eu. destruct kind; rewrite ?Eu, ?orb_true_r;
        reflexivity.
    + rewrite (W8S.rebuild_let_other F sol pdc ucids ff en x kind d body Hpr
                 Hnc Hns).
      destruct (is_dead_var sol x kind); [ reflexivity | ].
      destruct (is_var_used sol x kind) eqn:Eu; [ | exact IH' ].
      cbn [rb_used]. rewrite IH', andb_true_r.
      unfold is_var_used in Eu. destruct kind; rewrite ?Eu, ?orb_true_r;
        reflexivity.
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp Hv en Hpr Hpl.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [params_ok] in Hv. apply andb_true_iff in Hv as [Hvh Hvb].
    cbn [plain_rebuild_expr] in Hpl. apply andb_true_iff in Hpl as [Hph Hpb].
    cbn [rebuild_expr].
    set (mask := handler_mask sol (handler_is_exn_handler h) h).
    pose proof (IH Hb Hvb (bind_continuations en [(k, mask)]) eq_refl Hpb)
      as IH'.
    destruct (among _ _); [ | exact IH' ].
    cbn [rb_used]. rewrite IH', andb_true_r.
    exact (IHh Hh Hvh en true true Hpr Hph).
  - intros handlers body IHh IH Hp Hv en Hpr Hpl.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [params_ok] in Hv. apply andb_true_iff in Hv as [Hvhs Hvb].
    cbn [plain_rebuild_expr] in Hpl.
    apply andb_true_iff in Hpl as [Hphs Hpb].
    rewrite forallb_forall in Hhs, Hvhs, Hphs.
    cbn [rebuild_expr].
    set (en' := bind_continuations en _).
    cbn [rb_used]. apply andb_true_iff. split.
    + apply forallb_forall. intros [k h1] Hin.
      apply in_map_iff in Hin as ([k' h] & Heq & Hin). injection Heq as <- <-.
      exact (IHh k' h Hin (Hhs _ Hin) (Hvhs _ Hin) en' false false eq_refl
               (Hphs _ Hin)).
    + exact (IH Hb Hvb en' eq_refl Hpb).
  - intros ap _ _ en _ Hpl. cbn [plain_rebuild_expr] in Hpl.
    apply andb_true_iff in Hpl as [Hkept _].
    destruct (W8S.rebuild_apply_plain F sol pdc ucids ff en ap Hkept)
      as [E | E]; rewrite E; reflexivity.
  - intros ac _ _ en _ _. cbn [rebuild_expr]. unfold rebuild_apply_cont.
    destruct (rewrite_apply_cont sol en ac); reflexivity.
  - intros s arms _ _ en _ _. cbn [rebuild_expr]. unfold rebuild_switch.
    destruct (Keyed.is_empty _); reflexivity.
  - intros _ _ en _ _. reflexivity.
  - intros params md hb IH Hp Hv en dc nonrec Hpr Hpl.
    cbn [plain_handler] in Hp. cbn [handler_params_ok] in Hv.
    apply andb_true_iff in Hv as [Hvp Hvb].
    cbn [plain_rebuild_handler] in Hpl.
    cbn [rebuild_handler handler_used handler_mask handler_is_exn_handler].
    apply andb_true_iff. split.
    + apply forallb_forall. intros p Hin.
      destruct (kept_param_used sol (nonrec && hm_is_exn_handler md) params
                  (hm_params_kinds md) p Hvp Hin) as [H | [[He Hf] | H]];
        [ rewrite H; reflexivity | | rewrite H, !orb_true_r; reflexivity ].
      rewrite (kept_handler_metadata_exn _ params md).
      apply andb_true_iff in He as [Hn He']. rewrite Hn, He'. cbn [andb].
      apply orb_true_iff. left. apply orb_true_iff. right.
      exact (first_kept sol params (hm_params_kinds md) p Hf).
    + destruct (dc && existsb _ _); [ reflexivity | ].
      exact (IH Hp Hvb
               (bind_variables en (with_kinds params (hm_params_kinds md)))
               eq_refl Hpl).
Qed.

End Rebuilt.

(* ======================================================================== *)
(* The facts of the traversal                                               *)
(* ======================================================================== *)

Definition is_made (x : node) : Prop := ∃ m, x = Node_made m.

Section Shape.

(* The facts at the end of the traversal, the code ids whose code the
   first rebuild keeps, and the solution. *)
Variable Lfin : list fact.
Variable ok : code_id -> Prop.
Variable sol : solution.

Definition used (n : node) : Prop := s_has_usage sol n = true.

(* A node of a return of a witness. *)
Definition ret_node (n : node) : Prop :=
  ∃ b k, Fact_constructor b (Field_return_of_call k) n ∈ Lfin.

(* A parameter of a continuation in scope. *)
Definition param_good (p : node) : Prop :=
  (∃ x, p = Node_variable x ∧ used p) ∨ Fact_any_usage p ∈ Lfin
  ∨ (∃ i, ok i ∧ Fact_use (Node_code_id i) p ∈ Lfin) ∨ ret_node p
  ∨ (∃ x, p = Node_variable x ∧ nu p = true).

Definition good (g : fact) : Prop :=
  match g with
  | Fact_alias a f => f = Node_all_constants -> param_good a
  | Fact_propagate i _ _ => ∃ id, i = Node_code_id id ∧ ok id
  | Fact_alias_if_any_source c _ f => f = c ∨ is_made f
  | Fact_accessor a f base =>
    is_real_field f = true ->
    (∃ x, a = Node_variable x ∧ used a)
    ∨ (∃ i, ok i ∧ Fact_use (Node_code_id i) a ∈ Lfin)
    ∨ (∃ keep i, is_made keep ∧ ok i
                 ∧ Fact_accessor keep Field_is_int base ∈ Lfin
                 ∧ Fact_use (Node_code_id i) keep ∈ Lfin
                 ∧ ∃ j k, f = Field_block j k)
  | Fact_constructor b (Field_block _ _) _ =>
    Fact_constructor b Field_is_int Node_all_constants ∈ Lfin
  | _ => True
  end.

Definition dep_good (d : apply_dep) : Prop :=
  ad_apply_closure d <> Node_all_constants
  ∧ ∀ i, ad_function_containing_apply_expr d = Some i -> ok i.

Definition cd_good (id : code_id) (cd : code_dep) : Prop :=
  ok id ∧ (∀ n, n ∈ cd_nodes cd -> is_made n)
  ∧ ret_node (cd_exn cd) ∧ (∀ n, n ∈ cd_return cd -> ret_node n).

Definition all_good (a : acc) : Prop :=
  (∀ g, g ∈ acc_facts a -> good g)
  ∧ (∀ d, d ∈ acc_apply_deps a -> dep_good d)
  ∧ (∀ id cd, lookup id (acc_code_deps a) = Some cd -> cd_good id cd).

Definition env_ok (env : traverse_env) : Prop :=
  (∀ id, env_current_code_id env = Some id -> ok id)
  ∧ (∀ k ps, lookup k (FlambdaReaperTraversal.env_conts env) = Some ps ->
       ∀ p, p ∈ ps -> param_good p).

(* Each fact of a list given by a term, but those the cases name, is
   good. *)
Ltac nog_tac :=
  let g := fresh "g" in let H := fresh "H" in
  intros g H;
  repeat match type of H with
  | In _ (_ ++ _) => apply in_app_or in H; destruct H as [H | H]
  | In _ (map _ _) =>
    let y := fresh "y" in
    apply in_map_iff in H; destruct H as [y [H _]]
  | In _ (flat_map _ _) =>
    let y := fresh "y" in
    apply in_flat_map in H; destruct H as [y [_ H]]
  | In _ (_ :: _) => destruct H as [H | H]
  | In _ [] => destruct H
  | In _ (match ?t with _ => _ end) => destruct t
  end;
  repeat match goal with y : prod _ _ |- _ => destruct y end;
  subst; cbn [good is_real_field]; try exact I;
  try (intros Hf; discriminate Hf).

Lemma ag_add (L : list fact) (a : acc) :
  all_good a -> (∀ g, g ∈ L -> good g) -> all_good (add_facts L a).
Proof.
  intros (H1 & H2 & H3) HL. split; [ | split; [ exact H2 | exact H3 ] ].
  intros g Hg. cbn in Hg.
  apply in_app_or in Hg as [Hg | Hg]; [ exact (HL g Hg) | exact (H1 g Hg) ].
Qed.

Lemma ag_keeps (a a' : acc) :
  all_good a -> acc_facts a' = acc_facts a ->
  acc_apply_deps a' = acc_apply_deps a ->
  acc_code_deps a' = acc_code_deps a -> all_good a'.
Proof.
  intros (H1 & H2 & H3) E1 E2 E3. split; [ | split ].
  - intros g Hg. rewrite E1 in Hg. exact (H1 g Hg).
  - intros d Hd. rewrite E2 in Hd. exact (H2 d Hd).
  - intros id cd Hl. rewrite E3 in Hl. exact (H3 id cd Hl).
Qed.

Lemma ag_fresh (a : acc) : all_good a -> all_good (snd (fresh a)).
Proof. intros H. exact (ag_keeps a _ H eq_refl eq_refl eq_refl). Qed.

Lemma fresh_made (a : acc) : is_made (fst (fresh a)).
Proof. exists (acc_next a). reflexivity. Qed.

Lemma ag_fresh_list (n : nat) (a : acc) :
  all_good a -> all_good (snd (fresh_list n a)).
Proof.
  revert a. induction n as [ | n IH]; intros a H; [ exact H | ].
  cbn [fresh_list]. destruct (fresh a) as [x a0] eqn:E.
  destruct (fresh_list n a0) as [xs a1] eqn:E1. cbn [snd].
  specialize (IH a0). rewrite E1 in IH. apply IH.
  pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0.
Qed.

Lemma fresh_list_made (n : nat) :
  ∀ (a : acc) (x : node), x ∈ fst (fresh_list n a) -> is_made x.
Proof.
  induction n as [ | n IH]; intros a x Hx; [ destruct Hx | ].
  cbn [fresh_list] in Hx. destruct (fresh a) as [y a0] eqn:E.
  destruct (fresh_list n a0) as [ys a1] eqn:E1. cbn [fst] in Hx.
  destruct Hx as [<- | Hx].
  - pose proof (fresh_made a) as M. rewrite E in M. exact M.
  - specialize (IH a0 x). rewrite E1 in IH. exact (IH Hx).
Qed.

Lemma ag_note (s : simple) (a : acc) : all_good a -> all_good (note_simple s a).
Proof. intros H. destruct s; exact (ag_keeps a _ H eq_refl eq_refl eq_refl).
Qed.

Lemma ag_notes (l : list simple) (a : acc) :
  all_good a -> all_good (note_simples l a).
Proof.
  unfold note_simples. revert a. induction l as [ | s l IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_note. exact H.
Qed.

Lemma ag_push_apply (d : apply_dep) (a : acc) :
  all_good a -> dep_good d -> all_good (push_apply_dep d a).
Proof.
  intros (H1 & H2 & H3) Hd. split; [ exact H1 | split; [ | exact H3 ] ].
  intros d' [<- | Hd']; [ exact Hd | exact (H2 d' Hd') ].
Qed.

Lemma ag_push_closure (d : closure_dep) (a : acc) :
  all_good a -> all_good (push_closure_dep d a).
Proof. intros H. exact (ag_keeps a _ H eq_refl eq_refl eq_refl). Qed.

Lemma ag_add_code_dep (id : code_id) (cd : code_dep) (a : acc) :
  all_good a -> cd_good id cd -> all_good (add_code_dep id cd a).
Proof.
  intros (H1 & H2 & H3) Hc. split; [ exact H1 | split; [ exact H2 | ] ].
  intros id' cd' Hl. cbn [add_code_dep acc_code_deps] in Hl.
  rewrite lookup_cons in Hl.
  destruct (Pos.eqb id' id) eqn:E.
  - apply Pos.eqb_eq in E. subst id'. injection Hl as <-. exact Hc.
  - exact (H3 id' cd' Hl).
Qed.

Lemma incl_back (a a' : acc) :
  incl (acc_facts a') Lfin -> grows a a' -> incl (acc_facts a) Lfin.
Proof.
  intros H G0. eapply incl_tran; [ apply grows_facts; exact G0 | exact H ].
Qed.

(* [add_apply]: the aliases on any source are to the callee or to a made
   node; the closure of the apply dep is the callee or a made node. *)
Lemma ag_add_apply (env : traverse_env) (id : code_id) (cl cw : node)
    (b : bool) (a : acc) :
  env_ok env -> cl <> Node_all_constants -> all_good a ->
  all_good (add_apply env id cl cw b a).
Proof.
  intros Henv Hc H. unfold add_apply.
  assert (Hcaller : ∀ i, env_current_code_id env = Some i -> ok i)
    by exact (proj1 Henv).
  destruct b.
  - pose proof (ag_fresh a H) as G1. pose proof (fresh_made a) as M1.
    destruct (fresh a) as [n1 a1] eqn:E1. cbn [snd fst] in G1, M1.
    pose proof (ag_fresh a1 G1) as G2. pose proof (fresh_made a1) as M2.
    destruct (fresh a1) as [n2 a2] eqn:E2. cbn [snd fst] in G2, M2.
    apply ag_push_apply; [ apply ag_add; [ exact G2 | ] | ].
    + intros g [<- | [<- | []]]; cbn [good]; [ left; reflexivity | right ].
      exact M2.
    + split; [ cbn; destruct M1 as (m & ->); discriminate | exact Hcaller ].
  - apply ag_push_apply; [ exact H | ]. split; [ exact Hc | exact Hcaller ].
Qed.

Lemma ag_find_cont (env : traverse_env) (c : continuation) (n : nat)
    (a : acc) :
  all_good a -> all_good (snd (find_cont env c n a)).
Proof.
  intros H. unfold find_cont. destruct (lookup c _); [ exact H | ].
  destruct (fresh_list n a) as [ps b] eqn:E. cbn [snd].
  apply ag_add; [ | nog_tac ].
  pose proof (ag_fresh_list n a H) as G0. rewrite E in G0. exact G0.
Qed.

(* The parameters that [find_cont] gives are parameters of a continuation
   in scope, or fresh ones with any usage. *)
Lemma find_cont_params (env : traverse_env) (c : continuation) (n : nat)
    (a : acc) :
  env_ok env -> incl (acc_facts (snd (find_cont env c n a))) Lfin ->
  ∀ p, p ∈ fst (find_cont env c n a) -> param_good p.
Proof.
  intros Henv Hinc p Hp. unfold find_cont in *.
  destruct (lookup c _) as [ps | ] eqn:L.
  - exact (proj2 Henv c ps L p Hp).
  - destruct (fresh_list n a) as [ps b] eqn:E. cbn [fst snd] in Hp, Hinc.
    right. left. apply Hinc.
    cbn [add_code_dep add_fact add_facts acc_facts]. apply in_or_app. left.
    apply in_map. exact Hp.
Qed.

Lemma ag_cond_any_usage (env : traverse_env) (s : simple) (a : acc) :
  all_good a -> all_good (cond_any_usage env s a).
Proof.
  intros H. unfold cond_any_usage.
  destruct (env_current_code_id env); apply ag_add;
    try (apply ag_note; exact H); nog_tac.
Qed.

Lemma ag_cond_alias (env : traverse_env) (x y : node) (a : acc) :
  env_ok env -> x <> Node_all_constants -> all_good a ->
  all_good (cond_alias env x y a).
Proof.
  intros Henv Hx H. unfold cond_alias.
  destruct (env_current_code_id env) as [id | ] eqn:Eid; apply ag_add;
    try exact H; intros g [<- | []]; cbn [good].
  - exists id. split; [ reflexivity | exact (proj1 Henv id Eid) ].
  - intros E. contradiction.
Qed.

Lemma ag_block_deps (base : node) (fields : list simple) (a : acc) :
  incl (acc_facts (block_deps base fields a)) Lfin ->
  all_good a -> all_good (block_deps base fields a).
Proof.
  intros Hinc H. unfold block_deps in *. apply ag_add;
    [ apply ag_notes; exact H | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg].
  - apply in_map_iff in Hg as ([i s] & <- & _). cbn [good].
    apply Hinc. cbn [add_code_dep add_fact add_facts acc_facts].
    apply in_or_app. left. apply in_or_app. right. left. reflexivity.
  - destruct Hg as [<- | [<- | []]]; exact I.
Qed.

Lemma ag_accessor_fact (x : variable) (f : field) (s : simple) (a : acc) :
  all_good a -> (is_real_field f = true -> used (Node_variable x)) ->
  all_good (add_fact (Fact_accessor (Node_variable x) f (node_of_simple s))
              (note_simple s a)).
Proof.
  intros H Hx. apply ag_add; [ apply ag_note; exact H | ].
  intros g [<- | []]. cbn [good]. intros Hr. left. exists x.
  split; [ reflexivity | exact (Hx Hr) ].
Qed.

Lemma ag_default (env : traverse_env) (x : variable) (p : prim)
    (ns : list node) (a : acc) :
  all_good a ->
  all_good
    (add_facts
       (Fact_any_source (Node_variable x)
        :: map (fun from => Fact_use (Node_variable x) from) ns)
       (if prim_has_arbitrary_effects p then cond_any_usage env (Var x) a
        else a)).
Proof.
  intros H. apply ag_add; [ | nog_tac ].
  destruct (prim_has_arbitrary_effects p);
    [ apply ag_cond_any_usage; exact H | exact H ].
Qed.

Lemma ag_traverse_prim (env : traverse_env) (x : variable) (p : prim)
    (args : list simple) (a : acc) :
  ((∀ r, p <> Region_primitive r) -> used (Node_variable x)) ->
  incl (acc_facts (traverse_prim env x p args a)) Lfin ->
  all_good a -> all_good (traverse_prim env x p args a).
Proof.
  intros Hu Hinc H.
  assert (Hux : ∀ u, p = Unary u -> used (Node_variable x))
    by (intros u ->; apply Hu; intros r Hr; discriminate Hr).
  unfold traverse_prim in *.
  destruct p as [u | b | v | h | rp];
    [ destruct u | | destruct v | destruct h | destruct rp ];
    try destruct variant_only; try destruct mut;
    try (apply ag_block_deps; [ exact Hinc | exact H ]);
    destruct args as [ | s0 [ | s1 rest ] ];
    try (apply ag_default; exact H);
    try (apply ag_add;
         [ apply ag_accessor_fact;
           [ exact H | intros _; apply (Hux _ eq_refl) ] | ]; nog_tac);
    try (apply ag_accessor_fact;
         [ exact H | intros _; apply (Hux _ eq_refl) ]);
    try exact H.
  all: apply ag_add; [ apply ag_note; exact H | ]; nog_tac.
Qed.

Lemma ag_record_set (env : traverse_env)
    (closures : list (node * option code_id))
    (function_slots : list (function_slot * node))
    (value_slots : list (value_slot * simple)) :
  ∀ a, all_good a ->
  all_good (record_set_of_closures_deps env closures function_slots
              value_slots a).
Proof.
  unfold record_set_of_closures_deps.
  induction closures as [ | [base code] closures IH]; intros a H;
    [ exact H | ].
  cbn [List.fold_left]. apply IH. apply ag_add.
  - apply ag_notes. destruct code;
      [ apply ag_push_closure; exact H | exact H ].
  - nog_tac.
Qed.

Lemma ag_closures_of_set (x : variable) (slot : function_slot)
    (others : list (function_slot * variable)) :
  ∀ (decls : list (function_slot * code_id)) (a : acc),
    all_good a -> all_good (snd (closures_of_set x slot others decls a)).
Proof.
  induction decls as [ | [f id] decls IH]; intros a H; [ exact H | ].
  cbn [closures_of_set].
  destruct (if Pos.eqb f slot then (Node_variable x, a)
            else match lookup f others with
                 | Some y => (Node_variable y, a)
                 | None => fresh a
                 end) as [name b] eqn:E.
  assert (Hb : all_good b).
  { destruct (Pos.eqb f slot); [ injection E as _ <-; exact H | ].
    destruct (lookup f others); [ injection E as _ <-; exact H | ].
    pose proof (ag_fresh a H) as G0. rewrite E in G0. exact G0. }
  destruct (closures_of_set x slot others decls b) as [rest c] eqn:E2.
  pose proof (IH b Hb) as H1. rewrite E2 in H1. exact H1.
Qed.

Lemma ag_closure_of_set (env : traverse_env) (x : variable)
    (slot : function_slot) (decls : list (function_slot * code_id))
    (vs : list (value_slot * simple)) (a : acc) :
  all_good a -> all_good (traverse_closure_of_set env x slot decls vs a).
Proof.
  intros H. unfold traverse_closure_of_set.
  destruct (among slot (map fst (compact decls))); [ | exact H ].
  destruct (closures_of_set x slot (set_closures_of env x) (compact decls) a)
    as [closures b] eqn:E.
  pose proof (ag_closures_of_set x slot (set_closures_of env x)
                (compact decls) a H) as H1.
  rewrite E in H1. cbn [snd] in H1.
  exact (ag_record_set env _ _ _ b H1).
Qed.

Lemma ag_traverse_named (env : traverse_env) (x : variable)
    (kind : flambda_kind) (d : named) (a : acc) :
  plain_named kind d = true ->
  negb (value_or_naked kind) || s_has_usage sol (Node_variable x) = true ->
  incl (acc_facts (traverse_named env x d a)) Lfin ->
  all_good a -> all_good (traverse_named env x d a).
Proof.
  intros Hpl Hx Hinc H.
  assert (Hv : value_or_naked kind = true -> used (Node_variable x)).
  { intros E. rewrite E in Hx. exact Hx. }
  destruct d as [s | p args | id vs | slot decls vs | w c | pf w c
                | mf mt c ]; cbn [traverse_named] in *.
  - apply ag_add; [ apply ag_note; exact H | ].
    intros g [<- | []]. cbn [good]. intros _. left. exists x.
    split; [ reflexivity | apply Hv; cbn in Hpl; exact Hpl ].
  - apply ag_traverse_prim; [ | exact Hinc | exact H ].
    intros Hr. apply Hv. destruct p; cbn in Hpl; try exact Hpl.
    exfalso. eapply Hr. reflexivity.
  - discriminate Hpl.
  - exact (ag_closure_of_set env x slot decls vs a H).
  - discriminate Hpl.
  - apply ag_accessor_fact; [ exact H | ]. intros _. apply Hv.
    cbn in Hpl. exact Hpl.
  - apply ag_accessor_fact; [ exact H | ]. intros _. apply Hv.
    cbn in Hpl. exact Hpl.
Qed.

Lemma ag_known_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  env_ok env -> all_good a ->
  all_good (snd (make_known_arity_apply_widget env ap ret exn a)).
Proof.
  intros Henv H. unfold make_known_arity_apply_widget.
  pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
  destruct (fresh a) as [wit b] eqn:F1. cbn [snd] in G0.
  destruct (fresh b) as [cal c] eqn:F2. cbn [snd] in G0.
  pose proof (fresh_made c) as M3.
  destruct (fresh c) as [an d] eqn:F3. cbn [snd fst] in G0, M3 |- *.
  apply ag_cond_alias; [ exact Henv | destruct M3 as (m & ->); discriminate
                       | ].
  apply ag_add; [ | nog_tac ]. apply ag_notes. exact G0.
Qed.

Lemma ag_unknown_deps (ret : list node) (exn cal : node) :
  ∀ (gw : list (list simple * node)) (a : acc),
    all_good a -> all_good (unknown_arity_apply_deps ret exn cal gw a).
Proof.
  induction gw as [ | [first w] rest IH]; intros a H; [ exact H | ].
  cbn [unknown_arity_apply_deps].
  set (b := add_facts _ a).
  assert (Hb : all_good b) by (apply ag_add; [ exact H | nog_tac ]).
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | nog_tac ].
  - destruct (fresh b) as [v c] eqn:E. apply IH.
    apply ag_add; [ | nog_tac ].
    pose proof (ag_fresh b Hb) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_unknown_widget (env : traverse_env) (ap : apply_expr)
    (ret : list node) (exn : node) (a : acc) :
  env_ok env -> all_good a ->
  all_good (snd (make_unknown_arity_apply_widget env ap ret exn a)).
Proof.
  intros Henv H. unfold make_unknown_arity_apply_widget.
  destruct (fresh a) as [cal b] eqn:F1.
  set (b1 := add_fact (Fact_any_usage cal) b).
  set (groups := at_least_one_group _).
  destruct (fresh_list (length groups) b1) as [ws c] eqn:F2.
  set (c1 := note_simples (ap_args ap) c).
  set (d := unknown_arity_apply_deps ret exn cal (combine groups ws) c1).
  pose proof (fresh_made d) as M.
  destruct (fresh d) as [an d1] eqn:F3. cbn [fst] in M.
  assert (Hd1 : all_good d1).
  { pose proof (ag_fresh d) as G0. rewrite F3 in G0. apply G0.
    apply ag_unknown_deps. apply ag_notes.
    pose proof (ag_fresh_list (length groups) b1) as G1.
    rewrite F2 in G1. apply G1. apply ag_add; [ | nog_tac ].
    pose proof (ag_fresh a H) as G2. rewrite F1 in G2. exact G2. }
  destruct ws; [ exact Hd1 | ].
  apply ag_cond_alias; [ exact Henv | destruct M as (m & ->); discriminate
                       | exact Hd1 ].
Qed.

Section Calls.

Variable env : traverse_env.
Hypothesis Henv : env_ok env.

Lemma ag_call_kind (ap : apply_expr) (exn : node) (ret : list node)
    (a : acc) :
  callee_ok ap = true ->
  all_good a -> all_good (traverse_call_kind env ap exn ret a).
Proof.
  intros Hc H. unfold traverse_call_kind.
  assert (Hcl : node_of_simple (ap_callee ap) <> Node_all_constants).
  { unfold callee_ok in Hc. destruct (ap_callee ap); [ discriminate
                                                     | discriminate
                                                     | discriminate Hc ]. }
  set (b := note_simple (ap_callee ap) a).
  assert (Hb : all_good b) by (apply ag_note; exact H).
  destruct (ap_call_kind ap) as [id | | o].
  - pose proof (ag_known_widget env ap ret exn b Henv Hb) as Hw.
    destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd] in Hw.
    assert (Hc1 : all_good (add_fact (Fact_accessor cw
                    (Field_call_witness Known_arity_code_pointer)
                    (node_of_simple (ap_callee ap))) c))
      by (apply ag_add; [ exact Hw | nog_tac ]).
    destruct (env_should_preserve_direct_calls env);
      try destruct (negb _);
      first [ exact Hc1
            | apply ag_add_apply; [ exact Henv | exact Hcl | exact Hc1 ] ].
  - pose proof (ag_unknown_widget env ap ret exn b Henv Hb) as Hw.
    destruct (make_unknown_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd] in Hw.
    apply ag_add; [ exact Hw | nog_tac ].
  - pose proof (ag_known_widget env ap ret exn b Henv Hb) as Hw.
    destruct (make_known_arity_apply_widget env ap ret exn b) as [cw c]
      eqn:E. cbn [snd] in Hw.
    apply ag_add; [ exact Hw | nog_tac ].
Qed.

Lemma ag_traverse_apply (ap : apply_expr) (a : acc) :
  callee_ok ap = true ->
  incl (acc_facts (traverse_apply env ap a)) Lfin ->
  all_good a -> all_good (traverse_apply env ap a).
Proof.
  intros Hc Hinc H. unfold traverse_apply in *.
  pose proof (ag_find_cont env (ap_continuation ap)
                (length (unarize (ap_return_arity ap))) a H) as Hb.
  pose proof (grows_find_cont env (ap_continuation ap)
                (length (unarize (ap_return_arity ap))) a) as Gb.
  destruct (find_cont env (ap_continuation ap) _ a) as [rs b] eqn:K1.
  cbn [snd] in Hb, Gb.
  pose proof (ag_find_cont env (ap_exn_continuation ap)
                (Datatypes.S (length (ap_exn_extra_args ap))) b Hb) as Hc'.
  pose proof (find_cont_params env (ap_exn_continuation ap)
                (Datatypes.S (length (ap_exn_extra_args ap))) b Henv) as Hp.
  pose proof (grows_find_cont env (ap_exn_continuation ap)
                (Datatypes.S (length (ap_exn_extra_args ap))) b) as Gc.
  destruct (find_cont env (ap_exn_continuation ap) _ b) as [eps c] eqn:K2.
  cbn [snd fst] in Hc', Hp, Gc.
  destruct (match eps with
            | [] => fresh c
            | exn_param :: extra_params =>
              (exn_param,
               add_facts
                 (map (fun '(p, s) => Fact_alias p (node_of_simple s))
                    (combine extra_params (exn_extra_simples ap)))
                 (note_simples (exn_extra_simples ap) c))
            end) as [x d] eqn:E.
  assert (Gd : grows c d).
  { destruct eps as [ | p rest].
    - pose proof (grows_fresh c) as G0. rewrite E in G0. exact G0.
    - injection E as <- <-. eapply grows_trans;
        [ apply grows_notes | apply grows_add ]. }
  assert (Gk : grows d (traverse_call_kind env ap x rs d))
    by apply grows_call_kind.
  assert (Hincc : incl (acc_facts c) Lfin)
    by (apply (incl_back c _ Hinc); eapply grows_trans; [ exact Gd
                                                         | exact Gk ]).
  assert (Hd : all_good d).
  { destruct eps as [ | p rest].
    - pose proof (ag_fresh c Hc') as G0. rewrite E in G0. exact G0.
    - injection E as <- <-. apply ag_add; [ apply ag_notes; exact Hc' | ].
      intros g Hg. apply in_map_iff in Hg as ([p' s] & <- & Hin).
      cbn [good]. intros _. apply (Hp Hincc p'). right.
      exact (in_combine_l _ _ _ _ Hin). }
  exact (ag_call_kind ap x rs d Hc Hd).
Qed.

End Calls.

Lemma ag_apply_cont_deps (env : traverse_env) (ac : apply_cont) (a : acc) :
  env_ok env -> incl (acc_facts (apply_cont_deps env ac a)) Lfin ->
  all_good a -> all_good (apply_cont_deps env ac a).
Proof.
  intros Henv Hinc H. unfold apply_cont_deps in *.
  pose proof (ag_find_cont env (ac_continuation ac) (length (ac_args ac)) a H)
    as Hb.
  pose proof (find_cont_params env (ac_continuation ac) (length (ac_args ac))
                a Henv) as Hp.
  pose proof (grows_find_cont env (ac_continuation ac) (length (ac_args ac))
                a) as Gb.
  destruct (find_cont env (ac_continuation ac) _ a) as [ps b] eqn:E.
  cbn [fst snd] in Hb, Hp, Gb.
  assert (Hincb : incl (acc_facts b) Lfin).
  { apply (incl_back b _ Hinc). eapply grows_trans;
      [ apply grows_notes | apply grows_add ]. }
  apply ag_add; [ apply ag_notes; exact Hb | ].
  intros g Hg. apply in_map_iff in Hg as ([p s] & <- & Hin).
  cbn [good]. intros _. apply (Hp Hincb p).
  exact (in_combine_l _ _ _ _ Hin).
Qed.

Lemma ag_traverse_switch (env : traverse_env) (s : simple)
    (arms : list (Z * apply_cont)) (a : acc) :
  env_ok env -> incl (acc_facts (traverse_switch env s arms a)) Lfin ->
  all_good a -> all_good (traverse_switch env s arms a).
Proof.
  intros Henv Hinc H. unfold traverse_switch in *.
  revert Hinc.
  generalize (cond_any_usage env s a) (ag_cond_any_usage env s a H).
  induction (Keyed.compact Z.eqb arms) as [ | [k ac] l IH]; intros b Hb Hinc;
    [ exact Hb | ].
  cbn [List.fold_left] in Hinc |- *. apply IH; [ | exact Hinc ].
  apply ag_apply_cont_deps; [ exact Henv | | exact Hb ].
  apply (incl_back _ _ Hinc). apply grows_fold.
  intros a' [k' ac'] _. apply grows_apply_cont_deps.
Qed.

Lemma ag_exn_handler (env : traverse_env) (h : continuation_handler)
    (a : acc) :
  all_good a -> all_good (exn_handler_deps env h a).
Proof.
  intros H. unfold exn_handler_deps. destruct h as [[ | p rest] md hb];
    [ exact H | ].
  destruct (hm_is_exn_handler md); [ | exact H ].
  apply ag_cond_any_usage. apply ag_add; [ exact H | nog_tac ].
Qed.

(* The first parameter of an exception handler has any usage, or the use
   of the code that holds it. *)
Lemma exn_first_facts (env : traverse_env) (params : list variable)
    (md : handler_metadata) (hb : expr) (p : variable) (a : acc) :
  hm_is_exn_handler md = true -> first_is p params = true ->
  Fact_any_usage (Node_variable p)
    ∈ acc_facts (exn_handler_deps env (Handler params md hb) a)
  ∨ ∃ id, env_current_code_id env = Some id
          ∧ Fact_use (Node_code_id id) (Node_variable p)
            ∈ acc_facts (exn_handler_deps env (Handler params md hb) a).
Proof.
  intros He Hf. destruct params as [ | q rest]; [ discriminate Hf | ].
  cbn [first_is] in Hf. apply Pos.eqb_eq in Hf. subst q.
  unfold exn_handler_deps. rewrite He. unfold cond_any_usage.
  destruct (env_current_code_id env) as [id | ]; cbn.
  - right. exists id. split; [ reflexivity | left; reflexivity ].
  - left. left. reflexivity.
Qed.

Lemma ag_fold_handlers (env : traverse_env)
    (hs : list (continuation * continuation_handler)) :
  (∀ k h, (k, h) ∈ hs -> ∀ a,
     incl (acc_facts (traverse_handler env h a)) Lfin -> all_good a ->
     all_good (traverse_handler env h a)) ->
  (∀ k h, (k, h) ∈ hs -> ∀ a, grows a (traverse_handler env h a)) ->
  ∀ a,
    incl (acc_facts (List.fold_left (fun a '(_, h) => traverse_handler env h a)
                       hs a)) Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a '(_, h) => traverse_handler env h a) hs a).
Proof.
  intros Hstep Hgrow. induction hs as [ | [k h] hs IH]; intros a Hinc H;
    [ exact H | ].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ intros k' h' Hin; apply (Hstep k' h'); right; exact Hin
            | intros k' h' Hin; apply (Hgrow k' h'); right; exact Hin
            | exact Hinc | ].
  apply (Hstep k h (or_introl eq_refl) a); [ | exact H ].
  apply (incl_back _ _ Hinc). apply grows_fold. intros a' [k' h'] Hin.
  exact (Hgrow k' h' (or_intror Hin) a').
Qed.

Lemma lookup_add_rec_conts (env : traverse_env)
    (handlers : list (continuation * continuation_handler))
    (k : continuation) (ps : list node) :
  lookup k (FlambdaReaperTraversal.env_conts (add_rec_conts env handlers))
  = Some ps ->
  (∃ k' h, (k', h) ∈ handlers ∧ ps = handler_params h)
  ∨ lookup k (FlambdaReaperTraversal.env_conts env) = Some ps.
Proof.
  induction handlers as [ | [k0 h0] handlers IH]; intros L; [ right; exact L
                                                             | ].
  cbn [add_rec_conts fold_right] in L. cbn [add_cont
    FlambdaReaperTraversal.env_conts] in L.
  rewrite lookup_cons in L. destruct (Pos.eqb k k0).
  - injection L as <-. left. exists k0, h0. split; [ left; reflexivity
                                                  | reflexivity ].
  - destruct (IH L) as [(k' & h & Hin & E) | H]; [ left | right; exact H ].
    exists k', h. split; [ right; exact Hin | exact E ].
Qed.

Lemma shape_traverse :
  (∀ e, plain_expr e = true -> rb_used sol e = true ->
     calls_ok callee_ok e = true -> ∀ env a,
     env_ok env ->
     incl (acc_facts (traverse env e a)) Lfin -> all_good a ->
     all_good (traverse env e a))
  ∧ (∀ h, plain_handler h = true -> ∀ nonrec,
       handler_used sol nonrec h = true ->
       handler_calls_ok callee_ok h = true -> ∀ env a,
       env_ok env ->
       incl (acc_facts (traverse_handler env h a)) Lfin ->
       all_good a -> all_good (traverse_handler env h a)).
Proof.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => plain_expr e = true -> rb_used sol e = true ->
              calls_ok callee_ok e = true -> ∀ env a,
              env_ok env ->
              incl (acc_facts (traverse env e a)) Lfin -> all_good a ->
              all_good (traverse env e a))
           (fun h => plain_handler h = true -> ∀ nonrec,
              handler_used sol nonrec h = true ->
              handler_calls_ok callee_ok h = true -> ∀ env a,
              env_ok env ->
              incl (acc_facts (traverse_handler env h a)) Lfin ->
              all_good a -> all_good (traverse_handler env h a))).
  - intros x kind d body IH Hp Hu Hc env a Henv Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hn Hb].
    cbn [rb_used] in Hu. apply andb_true_iff in Hu as [Hx Hub].
    cbn [calls_ok] in Hc.
    cbn [traverse] in Hinc |- *.
    apply (IH Hb Hub Hc env _ Henv Hinc).
    apply (ag_traverse_named env x kind d a Hn Hx); [ | exact H ].
    apply (incl_back _ _ Hinc). apply (proj1 grows_traverse). exact Hb.
  - intros bindings body _ _ Hp. discriminate Hp.
  - intros k h body IHh IH Hp Hu Hc env a Henv Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hh Hb].
    cbn [rb_used] in Hu. apply andb_true_iff in Hu as [Huh Hub].
    cbn [calls_ok] in Hc. apply andb_true_iff in Hc as [Hch Hcb].
    cbn [traverse] in Hinc |- *.
    set (b := traverse_handler env h a) in *.
    set (c := exn_handler_deps env h b) in *.
    assert (Gc : grows c (traverse (add_cont env k (handler_params h)) body c))
      by (apply (proj1 grows_traverse); exact Hb).
    assert (Hincc : incl (acc_facts c) Lfin) by exact (incl_back c _ Hinc Gc).
    assert (Henv' : env_ok (add_cont env k (handler_params h))).
    { split; [ exact (proj1 Henv) | ].
      intros k' ps L p Hp'. cbn [add_cont FlambdaReaperTraversal.env_conts]
        in L.
      rewrite lookup_cons in L. destruct (Pos.eqb k' k);
        [ | exact (proj2 Henv k' ps L p Hp') ].
      injection L as <-. destruct h as [params md hb].
      cbn [handler_params] in Hp'. apply in_map_iff in Hp' as (q & <- & Hq).
      cbn [handler_used] in Huh. apply andb_true_iff in Huh as [Hq' _].
      rewrite forallb_forall in Hq'. specialize (Hq' q Hq).
      apply orb_true_iff in Hq' as [Hq' | Hq'];
        [ | right; right; right; right; exists q;
            split; [ reflexivity | exact Hq' ] ].
      apply orb_true_iff in Hq' as [Hq' | Hq'];
        [ left; exists q; split; [ reflexivity | exact Hq' ] | ].
      apply andb_true_iff in Hq' as [He Hf]. cbn [andb] in He.
      destruct (exn_first_facts env params md hb q b He Hf)
        as [Ha | (id & Eid & Ha)].
      - right. left. apply Hincc. exact Ha.
      - right. right. left. exists id.
        split; [ exact (proj1 Henv id Eid) | apply Hincc; exact Ha ]. }
    apply (IH Hb Hub Hcb (add_cont env k (handler_params h)) _ Henv' Hinc).
    apply ag_exn_handler.
    apply (IHh Hh true Huh Hch env a Henv); [ | exact H ].
    apply (incl_back b _ Hinc). eapply grows_trans; [ apply grows_exn_handler
                                                     | exact Gc ].
  - intros handlers body IHh IH Hp Hu Hc env a Henv Hinc H.
    cbn [plain_expr] in Hp. apply andb_true_iff in Hp as [Hhs Hb].
    cbn [rb_used] in Hu. apply andb_true_iff in Hu as [Huhs Hub].
    cbn [calls_ok] in Hc. apply andb_true_iff in Hc as [Hchs Hcb].
    rewrite forallb_forall in Hhs, Huhs, Hchs.
    cbn [traverse] in Hinc |- *.
    destruct (add_rec_conts_fields env handlers) as (Ec & _).
    set (env' := add_rec_conts env handlers) in *.
    assert (Henv' : env_ok env').
    { split; [ intros id Hid; apply (proj1 Henv); rewrite <- Ec; exact Hid
             | ].
      intros k' ps L p Hp'.
      destruct (lookup_add_rec_conts env handlers k' ps L)
        as [(k0 & h & Hin & ->) | L']; [ | exact (proj2 Henv k' ps L' p Hp') ].
      specialize (Huhs (k0, h) Hin). cbv beta iota in Huhs.
      destruct h as [params md hb]. cbn [handler_params] in Hp'.
      apply in_map_iff in Hp' as (q & <- & Hq).
      cbn [handler_used] in Huhs. apply andb_true_iff in Huhs as [Hq' _].
      rewrite forallb_forall in Hq'. specialize (Hq' q Hq).
      cbn [andb orb] in Hq'. rewrite orb_false_r in Hq'.
      apply orb_true_iff in Hq' as [Hq' | Hq'];
        [ left | right; right; right; right ]; exists q;
        split; [ reflexivity | exact Hq' | reflexivity | exact Hq' ]. }
    set (fold0 := List.fold_left _ handlers a) in *.
    assert (Gb : grows fold0 (traverse env' body fold0))
      by (apply (proj1 grows_traverse); exact Hb).
    apply (IH Hb Hub Hcb _ _ Henv' Hinc).
    assert (Hinc0 : incl (acc_facts fold0) Lfin)
      by exact (incl_back _ _ Hinc Gb).
    apply (ag_fold_handlers env' handlers); [ | | exact Hinc0 | exact H ].
    2: { intros k h Hin a0. apply (proj2 grows_traverse).
         exact (Hhs (k, h) Hin). }
    intros k h Hin a0 Hinc1 H0.
    exact (IHh k h Hin (Hhs (k, h) Hin) false (Huhs (k, h) Hin)
             (Hchs (k, h) Hin) env' a0 Henv' Hinc1 H0).
  - intros ap _ _ Hc env a Henv Hinc H. cbn [traverse] in Hinc |- *.
    cbn [calls_ok] in Hc.
    exact (ag_traverse_apply env Henv ap a Hc Hinc H).
  - intros ac _ _ _ env a Henv Hinc H. cbn [traverse] in Hinc |- *.
    exact (ag_apply_cont_deps env ac a Henv Hinc H).
  - intros s arms _ _ _ env a Henv Hinc H. cbn [traverse] in Hinc |- *.
    exact (ag_traverse_switch env s arms a Henv Hinc H).
  - intros _ _ _ env a _ _ H. exact H.
  - intros params md hb IH Hp nonrec Hu Hc env a Henv Hinc H.
    cbn [plain_handler] in Hp. cbn [handler_used] in Hu.
    apply andb_true_iff in Hu as [_ Hu].
    cbn [handler_calls_ok] in Hc.
    cbn [traverse_handler] in Hinc |- *.
    exact (IH Hp Hu Hc env a Henv Hinc H).
Qed.

(* The code. *)
Lemma indexed_of_in {A : Type} (l : list A) (x : A) :
  x ∈ l -> ∃ i, (i, x) ∈ indexed l.
Proof.
  unfold indexed. generalize 0. induction l as [ | y l IH]; intros k Hx;
    [ destruct Hx | ].
  cbn [length seq combine]. destruct Hx as [<- | Hx].
  - exists k. left. reflexivity.
  - destruct (IH (Datatypes.S k) Hx) as (i & Hi). exists i. right. exact Hi.
Qed.

Lemma known_witness_facts (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  is_made (fst (create_known_arity_call_witness id ps rs x a))
  ∧ Fact_constructor (fst (create_known_arity_call_witness id ps rs x a))
      (Field_return_of_call Exn) x
    ∈ acc_facts (snd (create_known_arity_call_witness id ps rs x a))
  ∧ ∀ r, r ∈ rs -> ∃ i,
      Fact_constructor (fst (create_known_arity_call_witness id ps rs x a))
        (Field_return_of_call (Normal i)) r
      ∈ acc_facts (snd (create_known_arity_call_witness id ps rs x a)).
Proof.
  unfold create_known_arity_call_witness.
  pose proof (fresh_made a) as M.
  destruct (fresh a) as [w b] eqn:E. cbn [fst snd] in M |- *.
  split; [ exact M | split ].
  - cbn. apply in_or_app. left. apply in_or_app. right.
    apply in_or_app. right. left. reflexivity.
  - intros r Hr. destruct (indexed_of_in rs r Hr) as (i & Hi). exists i.
    cbn. apply in_or_app. left. apply in_or_app. right. apply in_or_app.
    left. apply in_map_iff. exists (i, r). split; [ reflexivity | exact Hi ].
Qed.

Lemma ag_known_witness (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  all_good a ->
  all_good (snd (create_known_arity_call_witness id ps rs x a)).
Proof.
  intros H. unfold create_known_arity_call_witness.
  destruct (fresh a) as [w b] eqn:E. cbn [snd].
  apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0; exact G0
                | nog_tac ].
Qed.

Lemma ag_tupled_witnesses (id : code_id) (ps rs : list node) (x : node)
    (a : acc) :
  ok id ->
  incl (acc_facts (snd (create_unknown_arity_tupled_call_witnesses id ps rs x
                          a))) Lfin ->
  all_good a ->
  all_good (snd (create_unknown_arity_tupled_call_witnesses id ps rs x a)).
Proof.
  intros Hok Hinc H. unfold create_unknown_arity_tupled_call_witnesses in *.
  pose proof (ag_fresh _ (ag_fresh _ (ag_fresh a H))) as G0.
  destruct (fresh a) as [w b] eqn:E1. cbn [snd] in G0.
  destruct (fresh b) as [u c] eqn:E2. cbn [snd] in G0.
  pose proof (fresh_made c) as Mv.
  destruct (fresh c) as [v d] eqn:E3. cbn [snd fst] in G0, Hinc, Mv |- *.
  assert (Hkeep : Fact_accessor v Field_is_int u ∈ Lfin
                  ∧ Fact_use (Node_code_id id) v ∈ Lfin).
  { split; apply Hinc; cbn [add_facts acc_facts]; apply in_or_app; left;
      apply in_or_app; right; apply in_or_app; right; apply in_or_app; right;
      [ left | right; left ]; reflexivity. }
  apply ag_add; [ exact G0 | ].
  intros g Hg. apply in_app_or in Hg as [Hg | Hg];
    [ apply in_map_iff in Hg as ([i r] & <- & _); exact I | ].
  apply in_app_or in Hg as [Hg | Hg].
  - destruct Hg as [<- | [<- | [<- | []]]]; exact I.
  - apply in_app_or in Hg as [Hg | Hg].
    + apply in_map_iff in Hg as ([i p] & <- & _). cbn [good]. intros _.
      right. right. exists v, id.
      split; [ exact Mv | split; [ exact Hok | ] ].
      split; [ exact (proj1 Hkeep) | split; [ exact (proj2 Hkeep) | ] ].
      exists i, Value. reflexivity.
    + destruct Hg as [<- | [<- | []]]; cbn [good]; [ | exact I ].
      intros _. right. left. exists id. split; [ exact Hok | ].
      exact (proj2 Hkeep).
Qed.

Lemma ag_witness_deps (id : code_id) (rs : list node) (x : node) :
  ∀ (pw : list (list node * node)) (a : acc),
    all_good a -> all_good (unknown_arity_witness_deps id rs x pw a).
Proof.
  induction pw as [ | [first w] rest IH]; intros a H; [ exact H | ].
  cbn [unknown_arity_witness_deps].
  set (b := add_facts _ a).
  assert (Hb : all_good b) by (apply ag_add; [ exact H | nog_tac ]).
  destruct rest as [ | [f' nw] rest'].
  - apply ag_add; [ exact Hb | nog_tac ].
  - destruct (fresh b) as [v c] eqn:E. apply IH. apply ag_add; [ | nog_tac ].
    pose proof (ag_fresh b Hb) as G0. rewrite E in G0. exact G0.
Qed.

Lemma ag_unknown_witnesses (id : code_id) (t : bool) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  ok id ->
  incl (acc_facts (snd (create_unknown_arity_call_witnesses id t ar ps rs x
                          a))) Lfin ->
  all_good a ->
  all_good (snd (create_unknown_arity_call_witnesses id t ar ps rs x a)).
Proof.
  intros Hok Hinc H. unfold create_unknown_arity_call_witnesses in *.
  destruct t; [ exact (ag_tupled_witnesses id ps rs x a Hok Hinc H) | ].
  unfold create_unknown_arity_non_tupled_call_witnesses.
  destruct (fresh_list _ a) as [ws b] eqn:E. cbn [snd].
  apply ag_witness_deps.
  match type of E with
  | fresh_list ?n _ = _ =>
    pose proof (ag_fresh_list n a H) as G0; rewrite E in G0; exact G0
  end.
Qed.

Lemma unknown_witnesses_made (id : code_id) (t : bool) (ar : arity)
    (ps rs : list node) (x : node) (a : acc) :
  ∀ n, n ∈ fst (create_unknown_arity_call_witnesses id t ar ps rs x a) ->
    is_made n.
Proof.
  intros n Hn. unfold create_unknown_arity_call_witnesses in Hn.
  destruct t.
  - unfold create_unknown_arity_tupled_call_witnesses in Hn.
    pose proof (fresh_made a) as M.
    destruct (fresh a) as [w b] eqn:E1. destruct (fresh b) as [u c].
    destruct (fresh c) as [v d]. cbn [fst] in Hn, M.
    destruct Hn as [<- | []]. exact M.
  - unfold create_unknown_arity_non_tupled_call_witnesses in Hn.
    match type of Hn with
    | context [fresh_list ?k a] =>
      pose proof (fresh_list_made k a n) as M;
      destruct (fresh_list k a) as [ws b] eqn:E
    end.
    cbn [fst] in Hn, M. exact (M Hn).
Qed.

Lemma ag_prepare_code (id : code_id) (c : code) (a : acc) :
  ok id -> incl (acc_facts (prepare_code id c a)) Lfin ->
  all_good a -> all_good (prepare_code id c a).
Proof.
  intros Hok Hinc H. unfold prepare_code in *.
  pose proof (ag_fresh_list (length (code_result_kinds c)) a H) as G1.
  pose proof (fresh_list_made (length (code_result_kinds c)) a) as M1.
  destruct (fresh_list (length (code_result_kinds c)) a) as [rs b1] eqn:E1.
  cbn [fst snd] in G1, M1.
  pose proof (ag_fresh b1 G1) as G2. pose proof (fresh_made b1) as M2.
  destruct (fresh b1) as [x b2] eqn:E2. cbn [fst snd] in G2, M2.
  pose proof (ag_fresh b2 G2) as G3. pose proof (fresh_made b2) as M3.
  destruct (fresh b2) as [m b3] eqn:E3. cbn [fst snd] in G3, M3.
  pose proof (ag_fresh_list (length (code_params_kinds c)) b3 G3) as G4.
  pose proof (fresh_list_made (length (code_params_kinds c)) b3) as M4.
  destruct (fresh_list (length (code_params_kinds c)) b3) as [ps b4] eqn:E4.
  cbn [fst snd] in G4, M4.
  pose proof (ag_known_witness id ps rs x b4 G4) as G5.
  pose proof (known_witness_facts id ps rs x b4) as (M5 & K1 & K2).
  destruct (create_known_arity_call_witness id ps rs x b4) as [k b5] eqn:E5.
  cbn [fst snd] in G5, M5, K1, K2.
  pose proof (unknown_witnesses_made id (code_is_tupled c)
                (code_params_arity c) ps rs x b5) as M6.
  pose proof (grows_add [Fact_any_source (Node_code_id id)]) as Ga.
  assert (Hinc6 : incl (acc_facts (snd (create_unknown_arity_call_witnesses
                    id (code_is_tupled c) (code_params_arity c) ps rs x b5)))
                    Lfin).
  { destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
                (code_params_arity c) ps rs x b5) as [us b6] eqn:E6.
    cbn [snd] in Hinc |- *. intros g Hg. apply Hinc.
    cbn [add_code_dep add_fact add_facts acc_facts]. apply in_or_app.
    right. exact Hg. }
  pose proof (ag_unknown_witnesses id (code_is_tupled c) (code_params_arity c)
                ps rs x b5 Hok Hinc6 G5) as G6.
  pose proof (proj1 (keeps_unknown_witnesses id (code_is_tupled c)
                       (code_params_arity c) ps rs x b5)) as Gw.
  destruct (create_unknown_arity_call_witnesses id (code_is_tupled c)
              (code_params_arity c) ps rs x b5) as [us b6] eqn:E6.
  cbn [fst snd] in G6, M6, Gw.
  assert (Hinc5 : incl (acc_facts b5) Lfin).
  { intros g Hg. apply Hinc.
    cbn [add_code_dep add_fact add_facts acc_facts]. apply in_or_app. right.
    exact (grows_facts _ _ Gw g Hg). }
  apply ag_add_code_dep; [ apply ag_add; [ exact G6 | nog_tac ] | ].
  split; [ exact Hok | split; [ | split ] ].
  - intros n Hn. unfold cd_nodes in Hn. cbn [cd_params cd_my_closure cd_return
      cd_exn cd_known_arity_call_witness cd_unknown_arity_call_witnesses]
      in Hn.
    apply in_app_or in Hn as [Hn | Hn]; [ exact (M4 n Hn) | ].
    destruct Hn as [<- | Hn]; [ exact M3 | ].
    apply in_app_or in Hn as [Hn | Hn]; [ exact (M1 n Hn) | ].
    destruct Hn as [<- | [<- | Hn]]; [ exact M2 | exact M5 | exact (M6 n Hn) ].
  - exists k, Exn. apply Hinc5. exact K1.
  - intros n Hn. destruct (K2 n Hn) as (i & Hi). exists k, (Normal i).
    apply Hinc5. exact Hi.
Qed.

Lemma ag_traverse_code (env : traverse_env) (id : code_id) (c : code)
    (a : acc) :
  plain_expr (code_body c) = true -> rb_used sol (code_body c) = true ->
  calls_ok callee_ok (code_body c) = true -> ok id ->
  incl (acc_facts (traverse_code env id c a)) Lfin -> all_good a ->
  all_good (traverse_code env id c a).
Proof.
  destruct c as [params mc ret exn md body].
  cbn [code_body traverse_code]. intros Hp Hu Hc Hok Hinc H.
  destruct (lookup id (acc_code_deps a)) as [cd | ] eqn:L; [ | exact H ].
  destruct (proj2 (proj2 H) id cd L) as (_ & Hmade & Hexn & Hret).
  apply (proj1 shape_traverse body Hp Hu Hc (code_env env id ret exn cd) _);
    [ | exact Hinc | ].
  - split; [ intros id' Hid; cbn in Hid; injection Hid as E; subst;
             exact Hok | ].
    intros k ps Lk p Hp'. cbn [code_env FlambdaReaperTraversal.env_conts]
      in Lk.
    rewrite !lookup_cons in Lk. right. right. right. left.
    destruct (Pos.eqb k exn); [ injection Lk as <-; destruct Hp' as [<- | []];
                                exact Hexn | ].
    destruct (Pos.eqb k ret); [ injection Lk as <-; exact (Hret p Hp')
                              | discriminate Lk ].
  - apply ag_add; [ exact H | ].
    intros g [<- | Hg]; cbn [good].
    + intros E. destruct (Hmade (cd_my_closure cd)) as (m & Em).
      { unfold cd_nodes. apply in_or_app. right. left. reflexivity. }
      rewrite Em in E. discriminate E.
    + apply in_map_iff in Hg as ([p arg] & <- & Hin). cbn [good].
      intros E. subst arg.
      destruct (Hmade Node_all_constants) as (m & Em); [ | discriminate Em ].
      unfold cd_nodes. apply in_or_app. left.
      exact (in_combine_r _ _ _ _ Hin).
Qed.

Lemma ag_prepare_bindings (bs : list static_binding) :
  (∀ id c, Bind_code id c ∈ bs -> ok id) ->
  ∀ a,
    incl (acc_facts (List.fold_left (fun a b => prepare_binding b a) bs a))
      Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a b => prepare_binding b a) bs a).
Proof.
  intros Hok. induction bs as [ | b bs IH]; intros a Hinc H; [ exact H | ].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ intros id c Hin; apply (Hok id c); right; exact Hin
            | exact Hinc | ].
  destruct b as [id c | id | s k]; cbn [prepare_binding] in *; try exact H.
  apply (ag_prepare_code id c a (Hok id c (or_introl eq_refl))); [ | exact H ].
  intros g Hg. apply Hinc. exact (W6PP.prepare_fold_facts bs _ g Hg).
Qed.

Lemma ag_traverse_bindings (env : traverse_env) (bs : list static_binding) :
  (∀ id c, Bind_code id c ∈ bs ->
     plain_expr (code_body c) = true ∧ rb_used sol (code_body c) = true
     ∧ calls_ok callee_ok (code_body c) = true ∧ ok id) ->
  ∀ a,
    incl (acc_facts (List.fold_left (fun a b => traverse_binding env b a) bs
                       a)) Lfin ->
    all_good a ->
    all_good (List.fold_left (fun a b => traverse_binding env b a) bs a).
Proof.
  intros Hpl. induction bs as [ | b bs IH]; intros a Hinc H; [ exact H | ].
  cbn [List.fold_left] in Hinc |- *.
  apply IH; [ intros id c Hin; apply (Hpl id c); right; exact Hin
            | exact Hinc | ].
  destruct b as [id c | id | s k]; cbn [traverse_binding] in *; try exact H.
  destruct (Hpl id c (or_introl eq_refl)) as (Hb & Hu & Hc & Hok).
  apply (ag_traverse_code env id c a Hb Hu Hc Hok); [ | exact H ].
  apply (incl_back _ _ Hinc). apply grows_fold. intros a' b' Hb'.
  destruct b' as [id' c' | id' | s' k']; cbn [traverse_binding];
    try apply grows_refl.
  exact (grows_traverse_code env id' c' a'
           (proj1 (Hpl id' c' (or_intror Hb')))).
Qed.

(* The delayed deps. *)
Lemma apply_dep_facts_good (cds : finite_map code_dep) (d : apply_dep)
    (g : fact) :
  dep_good d -> (∀ id cd, lookup id cds = Some cd -> cd_good id cd) ->
  g ∈ apply_dep_facts cds d -> good g.
Proof.
  intros (Hcl & Hcaller) Hcds. unfold apply_dep_facts.
  destruct (lookup (ad_apply_code_id d) cds) as [cd | ] eqn:L.
  - destruct (Hcds _ cd L) as (_ & Hmade & _).
    assert (Hk : cd_known_arity_call_witness cd <> Node_all_constants).
    { destruct (Hmade (cd_known_arity_call_witness cd)) as (m & Em).
      - unfold cd_nodes. apply in_or_app. right. right. apply in_or_app.
        right. right. left. reflexivity.
      - rewrite Em. discriminate. }
    unfold alias_for_caller.
    destruct (ad_function_containing_apply_expr d) as [i | ] eqn:Ec;
      intros [<- | [<- | []]]; cbn [good].
    + exists i. split; [ reflexivity | exact (Hcaller i eq_refl) ].
    + exists i. split; [ reflexivity | exact (Hcaller i eq_refl) ].
    + intros E. contradiction.
    + intros E. contradiction.
  - destruct (ad_function_containing_apply_expr d);
      intros [<- | [<- | []]]; exact I.
Qed.

Lemma ag_add_closure_dep (cds : finite_map code_dep) (d : closure_dep)
    (a : acc) :
  (∀ id cd, lookup id cds = Some cd -> cd_good id cd) ->
  all_good a -> all_good (add_closure_dep cds d a).
Proof.
  intros Hcds H. unfold add_closure_dep.
  destruct (lookup (cld_closure_code_id d) cds) as [cd | ] eqn:L.
  - destruct (Hcds _ cd L) as (Hok & _).
    apply ag_add; [ exact H | ]. intros g [<- | [<- | Hg]];
      [ cbn [good]; eexists; split; [ reflexivity | exact Hok ]
      | exact I | ].
    destruct (cd_unknown_arity_call_witnesses cd); [ destruct Hg | ].
    destruct Hg as [<- | []]. exact I.
  - destruct (fresh a) as [w b] eqn:E.
    apply ag_add; [ pose proof (ag_fresh a H) as G0; rewrite E in G0;
                    exact G0 | nog_tac ].
Qed.

Lemma ag_fold_closure_deps (cds : finite_map code_dep)
    (l : list closure_dep) :
  (∀ id cd, lookup id cds = Some cd -> cd_good id cd) ->
  ∀ c, all_good c ->
    all_good (List.fold_left (fun a d => add_closure_dep cds d a) l c).
Proof.
  intros Hcds. induction l as [ | d l IH]; intros c Hc; [ exact Hc | ].
  cbn [List.fold_left]. apply IH. apply ag_add_closure_dep; assumption.
Qed.

Lemma ag_resolve (syms : list symbol) (a : acc) :
  all_good a -> all_good (resolve_delayed_deps syms a).
Proof.
  intros H. unfold resolve_delayed_deps.
  set (cds := acc_code_deps a).
  set (b := add_facts (flat_map (apply_dep_facts cds) (acc_apply_deps a)) a).
  assert (Hb : all_good b).
  { apply ag_add; [ exact H | ]. intros g Hg.
    apply in_flat_map in Hg as (d & Hd & Hg).
    exact (apply_dep_facts_good _ _ _ (proj1 (proj2 H) d Hd)
             (proj2 (proj2 H)) Hg). }
  apply ag_add; [ | nog_tac ].
  exact (ag_fold_closure_deps cds (acc_closure_deps b) (proj2 (proj2 H)) b
           Hb).
Qed.

End Shape.

(* ======================================================================== *)
(* The first rebuilt unit                                                   *)
(* ======================================================================== *)

Lemma calls_ok_mono (P Q : apply_expr -> bool) :
  (∀ ap, P ap = true -> Q ap = true) ->
  (∀ e, calls_ok P e = true -> calls_ok Q e = true)
  ∧ (∀ h, handler_calls_ok P h = true -> handler_calls_ok Q h = true).
Proof.
  intros HPQ.
  apply (FlambdaReaperFlowProofs.expr_handler_ind
           (fun e => calls_ok P e = true -> calls_ok Q e = true)
           (fun h => handler_calls_ok P h = true ->
                     handler_calls_ok Q h = true));
    cbn [calls_ok handler_calls_ok]; auto.
  - intros k h body H1 H2 H. apply andb_true_iff in H as [Ha Hb].
    rewrite (H1 Ha), (H2 Hb). reflexivity.
  - intros handlers body H1 H2 H. apply andb_true_iff in H as [Ha Hb].
    rewrite (H2 Hb), andb_true_r. rewrite forallb_forall in Ha |- *.
    intros [k h] Hin. exact (H1 k h Hin (Ha _ Hin)).
Qed.

Lemma args_kept_callee (F : facts) (sol : solution) (ap : apply_expr) :
  args_kept F sol ap = true -> callee_ok ap = true.
Proof.
  unfold args_kept, callee_ok. destruct (ap_callee ap); auto.
Qed.

Lemma ag_start (Lfin : list fact) (ok : code_id -> Prop) (sol : solution) :
  all_good Lfin ok sol start_acc.
Proof.
  split; [ | split ].
  - intros g Hg. cbn in Hg. destruct Hg as [<- | [<- | []]]; exact I.
  - intros d [].
  - intros id cd L. discriminate L.
Qed.

(* The traversal of a unit made of code whose bodies are good terms and
   whose code ids are [ok], and of a good term, or of a good term, gives
   good facts. *)
Lemma unit_good (flag : reaper_preserve_direct_calls) (u : unit_interface)
    (e1 : expr) (ok : code_id -> Prop) (sol : solution) :
  (∃ bs1 body1,
     e1 = Let_static bs1 body1 ∧ plain_expr body1 = true
     ∧ rb_used sol body1 = true ∧ calls_ok callee_ok body1 = true
     ∧ (∀ id c, Bind_code id c ∈ bs1 ->
          plain_expr (code_body c) = true ∧ rb_used sol (code_body c) = true
          ∧ calls_ok callee_ok (code_body c) = true ∧ ok id)
     ∧ (∀ s k, Bind_symbol s k ∉ bs1))
  ∨ (plain_expr e1 = true ∧ rb_used sol e1 = true
     ∧ calls_ok callee_ok e1 = true) ->
  all_good
    (acc_facts (unit_end (static_names symbols_of_binding e1)
                  (traverse (unit_env flag u e1) e1 start_acc)))
    ok sol
    (unit_end (static_names symbols_of_binding e1)
       (traverse (unit_env flag u e1) e1 start_acc)).
Proof.
  intros Hsh.
  assert (Hend : ∀ L syms a, all_good L ok sol a ->
                 all_good L ok sol (unit_end syms a)).
  { intros L syms a H. unfold unit_end. apply ag_resolve.
    apply ag_add; [ exact H | intros g [<- | []]; exact I ]. }
  assert (Hm1 : ∀ syms a,
             Fact_any_usage (Node_made 1) ∈ acc_facts (unit_end syms a)).
  { intros syms a. unfold unit_end.
    apply (grows_facts _ _ (grows_resolve _ _)). left. reflexivity. }
  assert (Hs2 : Fact_any_usage (Node_made 2) ∈ acc_facts start_acc)
    by (cbn; left; reflexivity).
  assert (Henv : ∀ e a syms,
             incl (acc_facts start_acc) (acc_facts a) ->
             env_ok (acc_facts (unit_end syms a)) ok sol (unit_env flag u e)).
  { intros e a syms Hi. split; [ intros id Hid; discriminate Hid | ].
    intros k ps L p Hp.
    cbn [unit_env FlambdaReaperTraversal.env_conts] in L.
    rewrite !lookup_cons in L. right. left.
    destruct (Pos.eqb k (unit_exn u)).
    - injection L as <-. destruct Hp as [<- | []].
      apply (grows_facts _ _ (grows_unit_end _ _)). apply Hi. exact Hs2.
    - destruct (Pos.eqb k (unit_return u)); [ | discriminate L ].
      injection L as <-. destruct Hp as [<- | []]. apply Hm1. }
  destruct Hsh as [(bs1 & body1 & -> & P1 & U1 & C1 & Hcode & Hns)
                  | (P1 & U1 & C1)].
  - assert (Hnos : forallb no_symbol bs1 = true).
    { apply forallb_forall. intros b0 Hb0.
      destruct b0 as [id0 c0 | id0 | s0 k0]; [ reflexivity | reflexivity | ].
      exfalso. exact (Hns s0 k0 Hb0). }
    set (syms := static_names symbols_of_binding (Let_static bs1 body1)).
    set (env1 := unit_env flag u (Let_static bs1 body1)).
    cbn [traverse].
    rewrite (static_fold_id env1 bs1 Hnos).
    set (P0 := List.fold_left (fun a b => prepare_binding b a) bs1 start_acc).
    set (B0 := List.fold_left (fun a b => traverse_binding env1 b a) bs1 P0).
    set (C0 := traverse env1 body1 B0).
    assert (G1 : grows B0 C0) by (apply (proj1 grows_traverse); exact P1).
    assert (G2 : grows P0 B0).
    { apply grows_fold. intros a' b' Hb'.
      destruct b' as [id' c' | id' | s' k']; cbn [traverse_binding];
        [ | apply grows_refl | exfalso; exact (Hns s' k' Hb') ].
      exact (grows_traverse_code env1 id' c' a'
               (proj1 (Hcode id' c' Hb'))). }
    assert (G0 : incl (acc_facts start_acc) (acc_facts P0))
      by apply W6PP.prepare_fold_facts.
    assert (I3 : incl (acc_facts C0) (acc_facts (unit_end syms C0)))
      by apply grows_facts, grows_unit_end.
    assert (Henv1 : env_ok (acc_facts (unit_end syms C0)) ok sol env1).
    { apply Henv. eapply incl_tran; [ exact G0 | ].
      eapply incl_tran; [ apply grows_facts; exact G2 | ].
      apply grows_facts. exact G1. }
    apply Hend.
    apply (proj1 (shape_traverse _ ok sol) body1 P1 U1 C1 env1 B0 Henv1 I3).
    apply (ag_traverse_bindings _ ok sol env1 bs1 Hcode).
    + eapply incl_tran; [ apply grows_facts; exact G1 | exact I3 ].
    + apply ag_prepare_bindings;
        [ intros id c Hin; exact (proj2 (proj2 (proj2 (Hcode id c Hin))))
        | | apply ag_start ].
      eapply incl_tran; [ apply grows_facts; exact G2 | ].
      eapply incl_tran; [ apply grows_facts; exact G1 | exact I3 ].
  - set (syms := static_names symbols_of_binding e1).
    set (env := unit_env flag u e1).
    assert (I3 : incl (acc_facts (traverse env e1 start_acc))
                   (acc_facts (unit_end syms (traverse env e1 start_acc))))
      by apply grows_facts, grows_unit_end.
    assert (Henv1 : env_ok (acc_facts (unit_end syms
                              (traverse env e1 start_acc))) ok sol env).
    { apply Henv. apply grows_facts. apply (proj1 grows_traverse).
      exact P1. }
    apply Hend.
    apply (proj1 (shape_traverse _ ok sol) e1 P1 U1 C1 env start_acc Henv1
             I3).
    apply ag_start.
Qed.

(* The facts of the traversal of the first rebuild of a unit of the class
   whose parameters of handlers are of kinds of values, with no call of a
   constant, are good, where the code ids that the first rebuild keeps
   are those with a use. *)
Theorem rebuilt_good (flag : reaper_preserve_direct_calls)
    (u : unit_interface) (e : expr) (F : facts) (sol : solution)
    (pdc : bool) (P : apply_expr -> bool) :
  (∀ ap, P ap = true -> callee_ok ap = true) ->
  plain_unit e = true -> unit_params_ok pkn e = true ->
  plain_rebuild F sol pdc (should_preserve_of_flag flag) e = true ->
  unit_calls_ok P (rebuild_unit F sol pdc e) = true ->
  ∃ L1, traverse_unit flag u (rebuild_unit F sol pdc e) = facts_of_list L1
    ∧ ∀ g, g ∈ L1 ->
        good L1 (fun id => s_has_usage sol (Node_code_id id) = true) sol g.
Proof.
  intros HP Hpu Hvu Hpr Hco.
  set (ok := fun id => s_has_usage sol (Node_code_id id) = true).
  set (pres := should_preserve_of_flag flag) in *.
  assert (Hmono : ∀ e0, calls_ok P e0 = true ->
                    calls_ok callee_ok e0 = true)
    by exact (proj1 (calls_ok_mono _ _ HP)).
  unfold rebuild_unit in Hco |- *.
  set (ucids := static_names code_ids_bound e) in *.
  set (ff := fresh_name (names_of e)) in *.
  set (prepared := unit_code_ids_prepared e) in *.
  assert (Hsh :
    (∃ bs1 body1,
       rebuild_expr F sol pdc ucids ff None empty_env e
       = Let_static bs1 body1
       ∧ plain_expr body1 = true ∧ rb_used sol body1 = true
       ∧ calls_ok callee_ok body1 = true
       ∧ (∀ id c, Bind_code id c ∈ bs1 ->
            plain_expr (code_body c) = true
            ∧ rb_used sol (code_body c) = true
            ∧ calls_ok callee_ok (code_body c) = true ∧ ok id)
       ∧ (∀ s k, Bind_symbol s k ∉ bs1))
    ∨ (plain_expr (rebuild_expr F sol pdc ucids ff None empty_env e) = true
       ∧ rb_used sol (rebuild_expr F sol pdc ucids ff None empty_env e)
         = true
       ∧ calls_ok callee_ok (rebuild_expr F sol pdc ucids ff None empty_env e)
         = true)).
  { destruct (plain_unit_cases e Hpu)
      as [(bs & body & Ee & Hpb & _ & Hb) | Hplain].
    - subst e. left.
      unfold plain_rebuild in Hpr. cbv beta zeta iota in Hpr.
      apply andb_true_iff in Hpr as [Hprs Hprb]. rewrite forallb_forall in Hprs.
      cbn [unit_params_ok] in Hvu. apply andb_true_iff in Hvu as [Hvs Hvb].
      rewrite forallb_forall in Hvs.
      set (bs1 := map (rbind F sol pdc ucids ff) bs).
      set (body1 := rebuild_expr F sol pdc ucids ff None
                      (bind_variables empty_env []) body).
      assert (Ee1 : rebuild_expr F sol pdc ucids ff None empty_env
                      (Let_static bs body) = Let_static bs1 body1).
      { unfold bs1, body1.
        rewrite <- (rebuild_bindings_plain F sol pdc ucids ff empty_env bs
                      Hpb).
        reflexivity. }
      rewrite Ee1 in Hco. cbn [unit_calls_ok] in Hco.
      apply andb_true_iff in Hco as [Hcos Hcob].
      rewrite forallb_forall in Hcos.
      exists bs1, body1. split; [ exact Ee1 | ].
      split; [ exact (proj1 (proj1 (rebuilt_plain F sol pdc ucids ff) body Hb
                                (bind_variables empty_env []) eq_refl)) | ].
      split; [ exact (proj1 (rebuilt_used F sol pdc pres ucids prepared ff)
                        body Hb Hvb (bind_variables empty_env []) eq_refl
                        Hprb) | ].
      split; [ exact (Hmono _ Hcob) | ].
      split.
      + intros id c Hin. unfold bs1 in Hin.
        pose proof (Hcos _ Hin) as Hc. cbn beta iota in Hc.
        apply in_map_iff in Hin as (b0 & Eb & Hb0).
        rewrite forallb_forall in Hpb. specialize (Hpb b0 Hb0).
        destruct b0 as [id0 c0 | id0 | s0 k0]; cbn [rbind] in Eb;
          [ | discriminate Eb | discriminate Hpb ].
        unfold is_code_id_used in Eb.
        destruct (s_has_usage sol (Node_code_id id0)) eqn:Eu;
          [ | discriminate Eb ].
        injection Eb as <- <-. cbn [plain_binding] in Hpb.
        specialize (Hprs _ Hb0). specialize (Hvs _ Hb0).
        cbn beta iota in Hprs, Hvs.
        split; [ apply W7C.rebuilt_code_plain; exact Hpb | ].
        split; [ | split; [ exact (Hmono _ Hc) | exact Eu ] ].
        destruct c0 as [params mc ret exn md cbody].
        cbn [code_body rebuild_code] in Hpb, Hprs, Hvs |- *.
        destruct (existsb _ _); [ reflexivity | ].
        exact (proj1 (rebuilt_used F sol pdc pres ucids prepared ff) cbody Hpb
                 Hvs (bind_variables empty_env
                        ((mc, Value)
                         :: with_kinds params (unarize (cm_params_arity md))))
                 eq_refl Hprs).
      + intros s k Hin.
        pose proof (rbind_no_symbol F sol pdc ucids ff bs Hpb) as Hn.
        rewrite forallb_forall in Hn. specialize (Hn _ Hin).
        discriminate Hn.
    - right.
      rewrite (plain_rebuild_term F sol pdc pres e Hplain) in Hpr.
      rewrite (W5S.unit_calls_ok_term _ _ (proj1 (proj1 (rebuilt_plain F sol
                 pdc ucids ff) e Hplain empty_env eq_refl))) in Hco.
      split; [ exact (proj1 (proj1 (rebuilt_plain F sol pdc ucids ff) e Hplain
                               empty_env eq_refl)) | ].
      split; [ | exact (Hmono _ Hco) ].
      assert (Hv : params_ok pkn e = true).
      { destruct e; try exact Hvu. discriminate Hplain. }
      exact (proj1 (rebuilt_used F sol pdc pres ucids prepared ff) e Hplain
               Hv empty_env eq_refl Hpr). }
  set (e1 := rebuild_expr F sol pdc ucids ff None empty_env e) in *.
  exists (acc_facts (unit_end (static_names symbols_of_binding e1)
                       (traverse (unit_env flag u e1) e1 start_acc))).
  split; [ exact (traverse_unit_eq flag u e1) | ].
  exact (proj1 (unit_good flag u e1 ok sol Hsh)).
Qed.

End NU.
